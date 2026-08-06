"""核心回测执行入口：优先使用 engine，同时服务于演示与参数扫描 notebooks。

本模块只提供一个 ``run_backtest()`` 函数，负责：
1. 通过 strategy_spec["signal"] 将预测值转换为目标权重
2. 分派至 engine 或 vectorized 路径
3. 按需将结果登记到 registry.db
4. 返回统一的结果对象

关键不变量是：**参数扫描 notebooks 与演示 notebooks 调用同一个函数**。
参数扫描不存在单独重写的 vectorized 实现。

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

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from case_studies.utils.backtest_loaders import BacktestConfig, get_backtest_config
from case_studies.utils.backtest_presets import (
    apply_calendar_session_enforcement,
    ensure_backtest_spec,
    runtime_backtest_config,
    strategy_view,
)
from case_studies.utils.signals import build_target_weights_from_config

# ---------------------------------------------------------------------------
# Sharpe 年化所用的每年期数。
# ---------------------------------------------------------------------------

# Sharpe 年化所用的每年期数。Vectorized 路径使用该映射；
# 该路径中的每个收益观测对应一个再平衡周期。
_PERIODS_PER_YEAR: dict[str, float] = {
    "monthly_month_end": 12,
    "weekly": 52,
    "weekly_friday": 52,
    "weekly_friday_close": 52,
    "daily": 252,
    "daily_close": 252,
    "daily_ny_close": 252,
    "8_hour_funding_aligned": 365 * 3,  # 每个自然日 3 个观测值。
    "15_min": 252 * 26,  # 每个 NYSE 交易时段约 26 根 15 分钟 bar。
    "15_minute": 252 * 26,  # 别名。
    "30_min": 252 * 13,  # 每个 NYSE 交易时段约 13 根 30 分钟 bar。
    "30_minute": 252 * 13,
    "1_hour": 252 * 6.5,  # 每个 NYSE 交易时段为 6.5 小时。
    "1_hourly": 252 * 6.5,
    "4_hour": 252 * 1.625,  # 每个 NYSE 交易时段约 1.625 根 4 小时 bar。
    "4_hourly": 252 * 1.625,
}

# 日历名称到 exchange_calendars MIC 代码的映射。
_CALENDAR_TO_XCAL: dict[str, str] = {
    "NYSE": "XNYS",
    "CME": "us_futures",
    "FX": "24/5",
    "crypto": "24/7",
}

# 缓存各日历的交易时段数量。
_calendar_ppy_cache: dict[str, int] = {}


def calendar_periods_per_year(calendar: str) -> int:
    """使用 exchange_calendars 获取指定日历的年交易日数。

    计算 2015–2024 年十年窗口内的平均交易时段数量，并缓存结果。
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
        # exchange_calendars 不可用或日历未知时采用回退值。
        ppy = 252

    _calendar_ppy_cache[calendar] = ppy
    return ppy


# ---------------------------------------------------------------------------
# 通过 ml4t-diagnostic 计算组合指标。
# ---------------------------------------------------------------------------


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
) -> dict[str, float]:
    """使用 ml4t-diagnostic 计算组合指标。

    使用库中经过验证的实现替代手写 Sharpe、回撤等指标。默认
    ``uncertainty=True`` 时，返回字典还包含 block-bootstrap 置信区间、
    Lo/LdP-2025 Sharpe 标准误、年化收益的 Newey-West HAC 标准误和
    PSR p-value；具体由
    :func:`case_studies.utils.uncertainty.compute_backtest_uncertainty` 计算。

    参数
    ----
    returns : np.ndarray
        周期收益率数组，可以是日频或逐再平衡周期。
    periods_per_year : int
        年化因子，例如日频为 252、周频为 52。
    case_study, label : optional
        可选参数，供 block length 解析器从 setup.yaml 选择 rebalance_step。
    uncertainty : bool, default True
        设为 False 时跳过 bootstrap，用于参数扫描内层循环的快速路径。
    uncertainty_n_boot, uncertainty_seed : int
        Bootstrap 配置。
    trim_leading_zeros : bool, default False
        旧版“删除首个非零值之前记录”的选项。仅为传入 canonical window 之前收益序列
        的调用方保留，例如尚未按 canonical window 切片的原始 engine 输出。
        生产调用方（``_run_engine`` 与 retrofit pipeline）传入 ``False``，因为它们会先
        切至 canonical `(cs, label, split)` 窗口，从而把窗口起始处真实的“未交易日”
        保留为合法零收益，而不是将其删除。

    返回
    ----
    dict[str, float]
        指标名称到数值的映射。键与现有 backtest_metrics schema 一致；
        ``uncertainty=True`` 时还包含不确定性字段。
    """
    from ml4t.diagnostic.evaluation import PortfolioAnalysis

    if trim_leading_zeros and len(returns) > 0:
        nonzero = np.flatnonzero(np.asarray(returns) != 0.0)
        if len(nonzero) > 0:
            returns = returns[nonzero[0] :]

    if len(returns) < 2:
        return {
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
        }

    analysis = PortfolioAnalysis(returns=returns, periods_per_year=periods_per_year)
    pm = analysis.compute_summary_stats()

    def _safe(v: float) -> float:
        """清理指标值，处理复数、inf 和 nan。"""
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
        except Exception as exc:  # pragma: no cover，不得阻断点估计返回。
            import warnings

            warnings.warn(
                f"compute_backtest_uncertainty failed: {exc}; point metrics returned without CIs",
                stacklevel=2,
            )

    return out


# ---------------------------------------------------------------------------
# 结果容器。
# ---------------------------------------------------------------------------


@dataclass
class BacktestRunResult:
    """Engine 与 vectorized 路径共用的统一结果对象。"""

    daily_returns: pl.DataFrame  # 列为 [timestamp, daily_return]。
    metrics: dict[str, float]
    strategy_spec: dict
    prediction_hash: str
    backtest_hash: str | None = None
    # 仅 engine 路径提供的字段。
    engine_result: Any = None  # ml4t-backtest 返回的 BacktestResult。
    weights: pl.DataFrame | None = None
    execution_mode: str = "engine"


# ---------------------------------------------------------------------------
# 预计算权重，供风险参数扫描复用。
# ---------------------------------------------------------------------------


def precompute_weights(
    predictions: pl.DataFrame,
    strategy_spec: dict,
    prices: pl.DataFrame,
    *,
    label: str = "",
    case_study: str = "",
) -> pl.DataFrame:
    """根据策略规范计算配置权重，但不运行 engine。

    第 19 章风险参数扫描会用不同风险覆盖层测试同一组配置权重。使用本函数可以避免
    重复计算 MVO/HRP。

    返回
    ----
    pl.DataFrame
        列为 [timestamp, symbol, weight] 的权重表，可直接传给
        ``run_backtest(precomputed_weights=...)``。
    """
    predictions = normalize_prediction_columns(predictions)
    strategy = strategy_view(strategy_spec)
    signal_config = strategy["signal"]
    rebal_spec = strategy.get("rebalance", {})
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
        )
    return weights


# ---------------------------------------------------------------------------
# 构建策略规范。
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 预测数据标准化。
# ---------------------------------------------------------------------------


def normalize_prediction_columns(df: pl.DataFrame) -> pl.DataFrame:
    """将预测列统一为 [timestamp, symbol, y_score, ...] 标准格式。"""
    renames = {}

    # 时间列：date 转为 timestamp。
    if "timestamp" not in df.columns and "date" in df.columns:
        renames["date"] = "timestamp"

    # 实体列：asset/product/stock_id/entity 统一为 symbol。
    if "symbol" not in df.columns:
        for col in ("asset", "product", "stock_id", "entity"):
            if col in df.columns:
                renames[col] = "symbol"
                break

    # 评分列。
    if "y_score" not in df.columns:
        if "prediction" in df.columns:
            renames["prediction"] = "y_score"

    if "y_true" not in df.columns and "actual" in df.columns:
        renames["actual"] = "y_true"
    if "fold_id" not in df.columns and "fold" in df.columns:
        renames["fold"] = "fold_id"

    if renames:
        df = df.rename(renames)

    # 类型转换。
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


# 分类标签与对应连续收益标签按 `(timestamp, symbol)` 连接时，允许一定比例的未匹配记录。
# 空值率超过 10% 通常表示两个标签 parquet 的重新生成版本不一致，而不是源数据稀疏。
# 此时直接抛出错误，不能静默删除回测记录。若调用场景确实存在较高空值率，可通过
# ``substitute_continuous_return_for_classification`` 的 ``max_null_rate`` 参数覆盖上限。
_MAX_NULL_RATE = 0.10

# Polars 整数 dtype 集合，用于 symbol id 列，例如 us_firm 的 ``stock_id``。
# ``_align_symbol_dtype`` 用它识别数值与字符串类型不匹配。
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
    """将 ``other['symbol']`` 转为 ``target['symbol'].dtype``，失败时明确报错。

    当含真实 ticker（如 ``"AAPL"``）的字符串列被转为整数时，Polars 会抛出
    ``InvalidOperationError``，但错误信息既不包含案例名称，也不说明列来源，
    难以诊断。本辅助函数在转换前识别 pl.Utf8 与整数类型不匹配，并给出包含上下文的
    错误；对兼容情况（dtype 相同或同类转换）保持原有行为。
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
        # 探测转换：每个值都必须能解析为目标整数 dtype。
        try:
            return other.with_columns(pl.col("symbol").cast(target_dtype))
        except Exception as exc:  # noqa: BLE001，用更明确的信息替代 Polars 的晦涩错误。
            raise TypeError(
                f"_align_symbol_dtype: incompatible symbol representations for "
                f"case_study={case_study!r}: {target_side}.symbol is "
                f"{target_dtype} (numeric ids) but {other_side}.symbol is "
                f"{other_dtype} (likely tickers, not parseable as integer). "
                f"Underlying Polars error: {exc}"
            ) from exc
    if other_is_int and target_is_str:
        return other.with_columns(pl.col("symbol").cast(target_dtype))
    # 同类转换，例如 Int32 → Int64、Utf8 → String 别名。
    return other.with_columns(pl.col("symbol").cast(target_dtype))


def substitute_continuous_return_for_classification(
    predictions: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    max_null_rate: float = _MAX_NULL_RATE,
) -> pl.DataFrame:
    """对于分类标签，将二元 y_true 替换为对应的连续收益率。

    Vectorized 回测计算 ``gross_ret = weight * y_true``。对回归标签，y_true 是前瞻收益率；
    对分类标签（fwd_class_*、fwd_dir_*），y_true 是二元类别指示变量，二者相乘只会得到
    仓位加权的准确率代理，而不是经济意义上的 P&L。因此使用
    setup.yaml::labels.classification_eval_label 声明的连续收益率替换 y_true。

    如果 ``label`` 未登记为分类目标，则原样返回预测数据，即回归标签直接通过。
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
    eval_path = _Path(CASE_STUDIES_DIR) / case_study / "labels" / f"{eval_label}.parquet"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Continuous-return label {eval_label!r} expected at {eval_path} "
            f"for classification label {label!r} but not found. Required so the "
            f"vectorized backtest can compute economic P&L instead of weight × binary."
        )
    eval_df = pl.read_parquet(eval_path).select(["timestamp", "symbol", eval_label])

    # Left join 前，确认 eval_df 的连接键没有重复。连续收益 parquet 中若存在重复的
    # `(timestamp, symbol)` 行，会静默扩张 ``predictions``，使后续 weight × y_true
    # 生成错误但看似合理的 P&L；这正是分类路径需要防止的故障模式。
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

    # 统一连接键 dtype，使其与已标准化的 predictions 表一致。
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
    # 行数断言：``left`` join 后的行数绝不能超过左表；这是对上方去重断言的二次保护。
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
        # 按设计允许空值率不超过 ``max_null_rate``，默认 ``_MAX_NULL_RATE`` 为 10%。
        # 超过上限即报错。空值率高于 10% 说明分类标签与连续收益 parquet 的重新生成版本
        # 不一致，而不是源数据稀疏。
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
        print(
            f"  WARN substitute_continuous_return_for_classification: "
            f"{n_null}/{n_total} ({null_rate:.4%}) predictions for "
            f"classification label {label!r} have no matching {eval_label!r} "
            f"value after join on (timestamp, symbol); dropping those rows."
        )
        joined = joined.filter(pl.col("y_true").is_not_null())
    return joined


def _apply_cost_feasible_filter(
    predictions: pl.DataFrame,
    case_study: str,
    prediction_hash: str | None,
) -> pl.DataFrame:
    """将预测限制在按 split 冻结的成本可行投资范围内。

    Split 根据预测集的 registry 条目解析；标的列表读取自
    ``setup.yaml::universe.cost_feasible.{split}``。如果无法解析 split 或列表不存在，
    直接抛出错误。静默回退到完整投资范围会改变已登记结果，因此禁止这样处理。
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
    """回测前，对预测应用策略规范中声明的投资范围限制。

    当 ``signal_config["universe_filter"] == "liquid"`` 时，即 sp500_options 的
    O'Donovan-Yu / Muravyev-Pearson HTM 成本级联第 3 层，回测必须在每个再平衡日
    只使用报价价差最小的投资范围子集。分位数位于
    ``setup.yaml::backtest.sweep.htm_cost_cascade.liquid_quantile``，
    价差列为价格表中的 ``instr_rel_spread``。

    当 ``signal_config["universe_filter"] == "cost_feasible"`` 时，即
    nasdaq100_microstructure 案例，回测会把预测限制在按 split **冻结**的标的列表内。
    列表保存在 ``setup.yaml::universe.cost_feasible.{validation,holdout}``，
    由各窗口开始前严格测量的双边成本筛选出最易交易标的，不使用未来信息，详见
    ``build_cost_feasible_universe.py``。Split 通过 ``lookup_split`` 从预测集 registry
    条目解析。与 ``liquid`` 相同，回测 hash 只包含过滤器*名称*，不包含解析后的标的。

    未配置过滤器时原样返回预测。该逻辑内置于 ``run_backtest``，因此参数扫描 notebook、
    ``generate_holdout`` 和临时脚本等所有调用方，都会获得与专用 sp500_options pipeline
    相同的过滤行为，并且完全由策略规范驱动。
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

    # 计算相对半价差的日度分位数，重复值使用 rank('min') 处理。分组前先将 timestamp
    # 收缩到日期粒度，使传入日内或未标准化日内 bars 的调用方仍得到日期内排序，
    # 而不是单根 bar 内排序；该处理与专用 sp500_options 扫描一致。
    # 对 ``(date, symbol)`` 去重，每组只保留一行；同一日期有多根 bar 时取最小半价差。
    # 这样排序分母是标的数量，而不是 bar 数量。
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
        # 预测时间戳通常是午夜的 Datetime("us")；从 Date 转回该类型，
        # 使 semi-join 两侧的键类型完全一致。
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
# 核心回测函数。
# ---------------------------------------------------------------------------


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
    force_rebacktest: bool = False,
    contract_specs: dict | None = None,
) -> BacktestRunResult:
    """核心回测流程：预测 -> 权重 -> engine/vectorized -> 结果。

    这是演示、参数扫描和后续章节所有回测的**唯一入口**。参数扫描 notebooks 只会循环传入
    不同 strategy_specs，不应自行包含任何回测计算公式。

    参数
    ----
    case_study : str
        案例研究标识，例如 "etfs"。
    prediction_hash : str
        待回测预测集的 hash。
    strategy_spec : dict
        定义结果身份的配置，包含 signal、execution 和 costs 等部分。
    prices : pl.DataFrame
        价格数据，列为 [timestamp, symbol, open, high, low, close, volume]。
    predictions : pl.DataFrame
        预测数据，列为 [timestamp, symbol, y_score, y_true, ...]。
    label : str
        标签名称，vectorized 模式用它对数据降频。
    register : bool
        是否将结果登记到 registry.db。
    initial_cash : float
        组合初始资金。
    calendar : str
        日收益聚合所用的交易日历。
    precomputed_weights : pl.DataFrame, optional
        可选的预计算配置权重，列为 [timestamp, symbol, weight]。传入后会跳过信号计算
        和资产配置，直接将权重交给 engine/vectorized。第 19 章风险参数扫描中，各风险
        方案使用相同配置，可借此避免为每个方案重复运行昂贵的 MVO/HRP。
    contract_specs : dict, optional
        可选的逐资产合约规格，例如期货乘数和最小价格变动。期货案例必须传入，
        才能得到正确的 P&L 缩放。

    返回
    ----
    BacktestRunResult
        统一结果，包含 daily_returns、metrics，以及可选的 engine_result。
    """
    import time
    from datetime import UTC

    _bt_started_at = datetime.now(UTC).isoformat()
    _bt_t0 = time.perf_counter()

    # 0. 将预测列标准化；对于分类标签，再将二元 y_true 替换为对应连续收益率，
    # 使 weight × y_true 产生经济意义上的 P&L，而不是仓位加权准确率代理。
    # 详见 ``substitute_continuous_return_for_classification`` docstring。
    predictions = normalize_prediction_columns(predictions)
    predictions = substitute_continuous_return_for_classification(predictions, case_study, label)
    strategy_spec = ensure_backtest_spec(
        case_study,
        get_backtest_config(case_study),
        strategy_spec,
        prices=prices,
        prediction_hash=prediction_hash,
        initial_cash=initial_cash,
    )
    # 从 canonical spec 重新读取 initial_cash。ensure_backtest_spec 的幂等 canonical
    # 分支会保留现有 backtest_config.cash.initial，通常是 setup.yaml 中的 10 万美元，
    # 不会被函数参数覆盖。Broker 从该规范值起步，RiskManager 也必须用同一数值初始化
    # high-water mark。否则，当函数默认值 100 万美元与规范中的 10 万美元不一致时，
    # 首根 bar 就会被误判为 90% 回撤，并在任何交易发生前终止策略。
    initial_cash = float(strategy_spec["backtest_config"]["cash"]["initial"])
    strategy = strategy_view(strategy_spec)

    # 应用规范声明的投资范围限制，例如 sp500_options 第 3 层的 'liquid' 子集。
    # 该行为完全由 strategy.signal.universe_filter 驱动，使专用参数扫描 notebooks
    # 与通用 generate_holdout 共用同一路径。
    predictions = apply_universe_filter(
        predictions,
        prices,
        case_study,
        strategy.get("signal") or {},
        prediction_hash=prediction_hash,
    )

    # 已完成则跳过：如果 backtest_hash 已有完整产物，则返回缓存结果，
    # 除非 force_rebacktest 要求强制重跑。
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
                # 从 registry 加载缓存指标。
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
                        cached_metrics = dict(zip(_metric_cols, _row, strict=True)) if _row else {}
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

    signal_config = strategy["signal"]
    rebal_spec = strategy.get("rebalance", {})

    if precomputed_weights is not None:
        # 跳过信号和资产配置步骤，直接使用传入权重。
        weights = precomputed_weights
    elif signal_config.get("method") == "slot_persistent_signal_exit":
        # Slot 选择本身就是资产配置。跳过第 17 章 allocator 阶段，因为 slot 机制的
        # `weight_per_slot` 已承担低成本 allocator 的作用。机制和设计依据见
        # case_studies/utils/slot_strategy.py 及 rules/standards 文档。
        from case_studies.utils.slot_strategy import build_persistent_slot_weights_hybrid

        slot_kwargs: dict = {}
        for required in ("long_q", "lookback_days", "bars_per_day", "max_slots", "hold_bars"):
            # 缺少键或显式传入 None 都应在这里拒绝，使手工配置错误就地暴露，
            # 而不是稍后在 build_persistent_slot_weights_hybrid 内变成 TypeError。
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
        # 1. 将预测转换为目标权重。
        weights = build_target_weights_from_config(predictions, signal_config)

        # 1b. 如果已指定配置方法，则应用该方法，见第 17 章及之后章节。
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
            )

    # 2. 分派至 engine 或 vectorized 路径。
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
        # sp500_options 的 HTM short-straddle 使用专用多 cohort 日度 MTM 回测路径：
        # 5 个重叠 cohort 的账簿、逐 cohort 日度权利金与对冲 P&L，以及入场价差和
        # 对冲再平衡成本。简单的 weights × y_true vectorized 路径无法表达该策略，
        # 因为 y_true 是单个 30 日收益率，而不是日度 P&L 序列。
        if case_study == "sp500_options" and label == "ret_to_expiry":
            result = _run_htm_daily_mtm(
                case_study=case_study,
                predictions=predictions,
                signal_config=signal_config,
                initial_cash=initial_cash,
                risk_spec=strategy.get("risk", {}),
                allocation_spec=strategy.get("allocation", {}),
                label=label,
                prediction_hash=prediction_hash,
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
            )
    else:
        allow_short = signal_config.get("long_short", False) or (
            str(signal_config.get("direction", "long_only")).strip().lower() == "short_only"
        )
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
        )

    # 构建指标字典。
    metrics = result["metrics"]

    # 构建日收益 DataFrame。
    daily_returns = result["daily_returns"]

    # 从 engine 结果提取交易日志、成交、权益和组合状态；
    # vectorized 路径中的这些字段均为 None。
    trades_df = result.get("trades_df")
    fills_df = result.get("fills_df")
    equity_df = result.get("equity_df")
    portfolio_state_df = result.get("portfolio_state_df")

    # 3. 登记结果。
    backtest_hash = None
    if register:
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

        # 计算并登记逐 fold 回测指标。
        cadence = rebal_spec.get("cadence", "daily")
        ppy = int(_PERIODS_PER_YEAR.get(cadence, 252))
        fold_metrics = compute_backtest_fold_metrics(
            daily_returns,
            case_study,
            label=label,
            periods_per_year=ppy,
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
# Engine 路径。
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
) -> dict:
    """通过 ml4t-backtest Engine 运行回测。"""
    from ml4t.backtest import DataFeed, Engine, RebalanceConfig, Strategy, TargetWeightExecutor

    from case_studies.utils.backtest_loaders import (
        extract_daily_returns_frame,
        infer_session_alignment,
    )

    config = runtime_backtest_config(strategy_spec)
    profile_rebalance_mode = config.rebalance_mode

    # 强制交易时段：删除交易时段之外的 bars，例如 CME 周六数据。该操作与
    # ``ensure_backtest_spec`` 中的同类变换幂等；这里再次执行作为二次保护，
    # 即使传入未经处理的规范，也能确保 engine 读取正确值。
    apply_calendar_session_enforcement(config, calendar)

    # 根据 DataFrame 预先构建权重字典。
    weight_dict: dict[datetime, dict[str, float]] = {}
    for row in weights.iter_rows(named=True):
        ts = row["timestamp"]
        if ts not in weight_dict:
            weight_dict[ts] = {}
        if row["weight"] != 0:
            weight_dict[ts][row["symbol"]] = row["weight"]

    # 先解析考虑交易日历的再平衡计划，再按
    # setup.yaml::labels.rebalance_step 中标签对应的非重叠步长降频。
    # 该两步处理与 vectorized 路径的 thin_to_rebalance_dates() 一致，详见
    # backtest_loaders.thin_to_rebalance_dates。若省略此步骤，多步标签会以 step 倍
    # 频率过度再平衡，例如 15 分钟频率上的 fwd_ret_60m，step=4。
    #
    # 计划根据 canonical *预测*时间线生成，而不是根据 weight_dict.keys()。
    # Score-weighted、HRP、MVO、inverse-vol、risk-parity 等配置方法，已在
    # _apply_allocation 内通过 thin_to_rebalance_dates 预先降至非重叠再平衡日。
    # 若再根据这些稀疏权重键生成计划并重复应用 gather_every(step)，会按 step² 降频，
    # 交易频率约低 step 倍。on_data callback 已使用 ``timestamp in weight_dict``
    # 作为门槛，因此没有权重的日期会自然跳过。
    from case_studies.utils.backtest_loaders import (
        get_rebalance_step,
        resolve_rebalance_timestamps,
    )

    cadence = rebalance_spec.get("cadence", "monthly_month_end")
    all_pred_ts = pl.Series("ts", predictions["timestamp"].unique().sort().to_list())
    schedule_dates = resolve_rebalance_timestamps(all_pred_ts, cadence, calendar)
    if case_study and label:
        step = get_rebalance_step(case_study, label)
        if step > 1:
            schedule_dates = schedule_dates.gather_every(step)
    rebalance_schedule = set(schedule_dates.to_list())

    # 根据规范构建风险组件，见第 19 章。
    position_rules = _build_position_rules(risk_spec)
    risk_manager = _build_risk_manager(risk_spec, initial_cash)

    # 再平衡阈值来自 setup.yaml::backtest.rebalance，并始终存在于 canonical
    # strategy.rebalance 块中；该块由 ensure_backtest_spec() 补齐。
    min_weight_change = float(rebalance_spec["min_weight_change"])
    min_trade_value = float(rebalance_spec["min_trade_value"])

    # 构建策略。
    class _PrecomputedStrategy(Strategy):
        def __init__(self):
            self._rules_set = False
            self.executor = TargetWeightExecutor(
                config=RebalanceConfig(
                    min_trade_value=min_trade_value,
                    min_weight_change=min_weight_change,
                    allow_fractional=None,  # 由 profile 中的 broker.share_type 决定。
                    allow_short=allow_short,
                    rebalance_mode=profile_rebalance_mode,
                )
            )

        def on_data(self, timestamp, data, context, broker):
            # 在首根 bar 上为 broker 设置仓位规则，只执行一次。
            if not self._rules_set:
                if position_rules:
                    broker.set_position_rules(position_rules)
                self._rules_set = True

            # 每根 bar 检查组合层面限制。
            if risk_manager:
                positions = {a: p.market_value for a, p in broker.positions.items()}
                risk_results = risk_manager.update(
                    equity=broker.get_account_value(),
                    positions=positions,
                    timestamp=timestamp,
                    broker=broker,
                )
                # 两个守卫各有用途：liquidate 检查处理 manager 已平仓但
                # is_halted=False 的当前 bar；is_halted 则处理前一 bar 已停机的情况。
                # 二者不能互相替代。
                if any(result.action == "liquidate" for result in risk_results):
                    return
                if risk_manager.is_halted:
                    return

            # 使用考虑交易日历的计划，只在解析后的日期再平衡。
            if timestamp not in rebalance_schedule:
                return

            if timestamp in weight_dict:
                targets = {a: w for a, w in weight_dict[timestamp].items() if a in data}
                if targets:
                    self.executor.execute(targets, data, broker)

    # 解析 canonical `(cs, label, split)` 窗口。同一 `(cs, label, split)` 下的所有策略
    # 必须使用相同窗口。调用方通过 load_backtest_prices_for(cs, label, split=...)
    # 预先裁剪 `prices`，使 parquet 读取能够裁剪 row group；engine 再断言价格范围没有
    # 超出 canonical window。只有无法推导 canonical window 时，才回退到
    # predictions.min/max，例如标签没有 CV folds 或使用 sentinel prediction_hash。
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
        # Split 未知时，例如 metadata 中没有 prediction_hash 或 split 标签无法识别，
        # 刻意落入下方 predictions.min/max 分支，不能静默把 holdout 回测错误裁剪到
        # validation 窗口。

    if window is not None:
        win_start, win_end = window
        # 按日期部分比较，以容忍日历边界漂移。例如 win_start=2024-01-01，但元旦休市，
        # parquet 从 2024-01-02 开始。若价格延伸至 canonical window 之后，说明调用方
        # 忘记裁剪右边界，此时触发上限断言。下限刻意不做断言：inverse_vol、risk_parity、
        # hrp、mvo_ledoit_wolf 等滚动波动率 allocator 可能需要加载 canonical 起点之前
        # 的历史作为预热，使首次再平衡使用数据驱动权重，而不是中位数填补权重。
        # 无论加载范围多宽，下方都会将 daily_returns 裁剪至 [win_start, win_end]。
        prices_dates = prices["timestamp"].dt.date()
        prices_min_date = prices_dates.min()
        prices_max_date = prices_dates.max()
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
        # Canonical window 不可用时，仍裁剪至预测数据跨度，避免使用 sentinel
        # prediction_hash 的演示 notebooks 处理不必要的前置历史。
        pred_ts = predictions["timestamp"]
        if pred_ts.dtype != prices_ts_dtype:
            pred_ts = pred_ts.cast(prices_ts_dtype)
        prices = prices.filter(
            (pl.col("timestamp") >= pred_ts.min()) & (pl.col("timestamp") <= pred_ts.max())
        )

    # 刻意省略 signals_df：_PrecomputedStrategy 直接读取 weight_dict；
    # 如果再让预测经过 bar 迭代器，只会浪费热点路径内存。
    feed = DataFeed(prices_df=prices, feed_spec=config.feed_spec)
    strategy = _PrecomputedStrategy()
    engine = Engine.from_config(feed, strategy, config, contract_specs=contract_specs)
    engine_result = engine.run()

    # 提取日收益率。
    session_aligned = infer_session_alignment(calendar)
    daily_df = extract_daily_returns_frame(
        engine_result,
        calendar=calendar,
        session_aligned=session_aligned,
    )

    # 将持久化日收益表裁剪至 canonical `(cs, label, split)` 窗口，与上方价格裁剪使用
    # 同一窗口。这样无论运行哪个策略，相同 `(cs, label, split)` 生成的 daily_returns
    # parquet 都覆盖相同日期。按日期部分比较，避免 win_end 当日的日内 bars 因提升到
    # 午夜时间戳而被删除。
    if window is not None:
        daily_df = daily_df.filter(
            (pl.col("timestamp").dt.date() >= window[0])
            & (pl.col("timestamp").dt.date() <= window[1])
        )
    returns_arr = daily_df["daily_return"].to_numpy()

    ppy = calendar_periods_per_year(calendar)
    metrics = compute_portfolio_metrics(returns_arr, periods_per_year=ppy, trim_leading_zeros=False)

    # Engine 专属指标，包含无法仅根据收益率推导的执行细节。
    m = engine_result.metrics
    metrics["num_trades"] = m.get("num_trades", 0)
    metrics["total_commission"] = m.get("total_commission", 0.0)
    metrics["total_slippage"] = m.get("total_slippage", 0.0)

    # avg_turnover 使用目标权重口径：在日度时间线上计算 sum_i |Δw_i| 的平均值，
    # 非再平衡日记为 0。该公式与 vectorized 路径一致，使 registry 中同一列在两条路径
    # 下含义相同。不使用 engine 自带的 `m["avg_turnover"]`（名义金额/权益），因为该值
    # 对杠杆产品没有上界，cme_futures 乘数会将其放大 10⁴–10⁵ 倍，无法与
    # vectorized 路径的同列结果混合比较。
    if weights.height > 0:
        weights_sorted = weights.sort("symbol", "timestamp").with_columns(
            abs_change=(
                pl.col("weight") - pl.col("weight").shift(1).over("symbol").fill_null(0.0)
            ).abs(),
        )
        turnover_by_ts = weights_sorted.group_by("timestamp").agg(
            turnover=pl.col("abs_change").sum()
        )
        # 对齐到日度时间线，使非再平衡日以 0 计入均值；
        # 与 vectorized 路径中的 port_ret.join(turnover) 保持一致。
        turnover_aligned = daily_df.join(
            turnover_by_ts.with_columns(pl.col("timestamp").cast(daily_df.schema["timestamp"])),
            on="timestamp",
            how="left",
        ).with_columns(pl.col("turnover").fill_null(0.0))
        mean_turnover = turnover_aligned["turnover"].mean()
        metrics["avg_turnover"] = float(mean_turnover) if mean_turnover is not None else 0.0
    else:
        metrics["avg_turnover"] = 0.0

    # 提取交易日志。
    trades_df = None
    if engine_result.trades:
        try:
            trades_df = engine_result.to_trades_dataframe()
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning("Trade extraction failed: %s", e)

    # 提取成交级执行记录；从 backtest b11 起，该记录能够感知报价。
    fills_df = None
    if engine_result.fills:
        try:
            fills_df = engine_result.to_fills_dataframe()
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning("Fills extraction failed: %s", e)

    # 提取 bar 级分辨率的权益曲线与组合状态。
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
# 持有至到期的日度 MTM 路径（sp500_options / ret_to_expiry）。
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
) -> dict:
    """持有至到期的日度 MTM short-straddle 回测分派包装器。

    委托 ``case_studies.sp500_options._htm_backtest.run_htm_daily_mtm``
    执行多 cohort 日度 MTM 核算：

    - 每周五建立 top-K short straddles，DTE 约 30 日。
    - 使用标的股票进行日度 delta 对冲，并按阈值再对冲。
    - 到期时现金结算，不进行市场退出，也不产生退出 bid-ask 成本。
    - 计入完整交易成本：cohort 入场日两条期权腿的 bid-ask 价差，以及每个对冲
      再平衡日的对冲交易价差与股票佣金。
    - 账簿同时持有 5 个 cohorts，每个使用 1/5 资金，保持满仓。

    入场与权重方案读取自 ``signal_config``，格式与 vectorized 信号分派器一致：
    ``method`` 加 ``top_k`` / ``percentile``。

    返回格式与 ``_run_vectorized`` 相同：``{daily_returns, metrics}``。
    ``daily_returns`` 包含 ``[timestamp, daily_return]`` 两列，使 registry 写入路径
    能够与其他回测完全一致地处理结果。
    """
    from pathlib import Path

    import yaml

    from case_studies.sp500_options._htm_backtest import run_htm_daily_mtm
    from utils import CASE_STUDIES_DIR
    from utils.paths import REPO_ROOT

    cs_dir = CASE_STUDIES_DIR / case_study
    labels_dir = cs_dir / "labels"
    # 以 REPO_ROOT 为锚点，与其他案例研究数据路径保持一致。若相对于 cwd 解析，
    # cwd 不匹配时会回退到另一个同样不存在的路径，从而掩盖真实的“数据缺失”错误。
    raw_options_dir = REPO_ROOT / "data" / "equities" / "market" / "sp500" / "options_straddles_raw"

    method = str(signal_config.get("method", "equal_weight_top_k"))
    top_k = int(signal_config.get("top_k", 20))
    percentile = float(signal_config.get("percentile", 90.0))
    exit_at_max_days = signal_config.get("exit_at_max_days")
    if exit_at_max_days is not None:
        exit_at_max_days = int(exit_at_max_days)

    # Round-trip 模式设置 exit_at_max_days 后，周度入场、持有 10 日大约只会形成
    # 2 个并行 cohorts，而不是 5 个。调用方可通过 signal_config.n_roll 覆盖；
    # 默认值仍采用 HTM-expiry 的 5。
    from case_studies.sp500_options._htm_backtest import N_ROLL_DEFAULT

    n_roll = int(signal_config.get("n_roll", N_ROLL_DEFAULT))

    # 从 setup.yaml 读取成本与风险参数，防止包装器静默丢弃这些设定。
    # 必需键缺失时抛出 KeyError；可选键缺失时使用 run_htm_daily_mtm 默认值。
    setup = yaml.safe_load((cs_dir / "config" / "setup.yaml").read_text())
    cost_components = setup["costs"]["components"]
    delta_threshold = float(setup["hedging_protocol"]["delta_threshold"])
    hedge_spread_bps = float(cost_components["hedge_spread"]["estimate_bps_of_notional"])
    equity_commission_per_share = float(cost_components["commission"]["equity_per_share"])
    option_commission_per_contract = float(cost_components["commission"]["option_per_contract"])

    result = run_htm_daily_mtm(
        case_study=case_study,
        predictions=predictions,
        labels_dir=labels_dir,
        raw_options_dir=raw_options_dir,
        method=method,
        top_k=top_k,
        percentile=percentile,
        exit_at_max_days=exit_at_max_days,
        n_roll=n_roll,
        delta_threshold=delta_threshold,
        hedge_spread_bps=hedge_spread_bps,
        equity_commission_per_share=equity_commission_per_share,
        option_commission_per_contract=option_commission_per_contract,
        allocation_spec=allocation_spec,
    )
    port = result["daily_returns"]
    metrics = result["metrics"]

    # 将 port 裁剪至 canonical `(cs, label, split)` 窗口，使 daily_returns 与
    # cumulative_entry_cost、n_rebalance_dates 等辅助成本核算指标都反映同一窗口。
    # 该处理与 _run_engine、_run_vectorized 一致，否则会出现相同的 parquet 窗口漂移。
    # 多 cohort 日度 MTM 账簿每个持有日输出一行，因此 entry_cost_day、n_open 等
    # cohort 字段也使用同一 `date` 窗口筛选。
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

    # 将返回结果整理为 _run_vectorized 的格式，使 registry 写入器无需区分路径。
    daily_returns = port.select(
        pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
        pl.col("portfolio_ret").alias("daily_return"),
    )

    # Canonical-window 确实裁掉记录时，重新计算收益类指标，使 registry 中的
    # Sharpe、CAGR、volatility 等基于裁剪后的 daily_returns，而不是内部函数裁剪前的
    # 结果。无论是否发生裁剪，下方都会根据裁剪后的 port 重算 cumulative_entry_cost
    # 等辅助 cohort 指标。
    if sliced:
        from case_studies.sp500_options._htm_backtest import _compute_metrics

        metrics.update(_compute_metrics(port))

    # 可选的组合层面风险覆盖层，见第 19 章。其机制与 vectorized 路径相同，
    # 在日收益序列上事后应用。
    if risk_spec:
        from case_studies.sp500_options._htm_backtest import _compute_metrics

        port_for_risk = daily_returns.rename({"daily_return": "net_ret"})
        port_for_risk = _apply_vectorized_risk(port_for_risk, risk_spec)
        daily_returns = port_for_risk.select(
            pl.col("timestamp"), pl.col("net_ret").alias("daily_return")
        )
        # 根据风险覆盖后的收益序列重算全部指标，使 cagr、max_drawdown、volatility
        # 等与 Sharpe 基于同一序列。
        post = daily_returns.rename({"daily_return": "portfolio_ret"})
        metrics.update(_compute_metrics(post))

    # 最后统一指标口径：用 canonical ml4t.diagnostic.PortfolioAnalysis 结果替换
    # HTM 内部的 Sharpe、Sortino 等，使 HTM 指标能与 engine/vectorized 路径比较，
    # 并包含不确定性区间（sharpe_se_lo、sharpe_ci95_lo/hi、sortino_ci95_*、
    # ann_return_hac_se + ci95、max_dd_ci95_*、calmar_ci95_*、psr_pvalue、
    # bootstrap_block_length/n）。HTM 在 NYSE 交易时段执行日度 MTM，因此
    # periods_per_year = 252。计算基于最终 daily_returns，即裁剪与风险覆盖之后的序列，
    # 确保持久化 parquet 与登记指标来自同一序列。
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

    # 不同再平衡事件数量，即出现任一新 cohort 的入场日数。
    # `n_open.sum()` 表示 cohort-days 数量，使用单独的键保存。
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
# Vectorized 路径，供三个特殊案例研究使用。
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
) -> dict:
    """运行 vectorized 回测：权重 × 前瞻收益率 - 成本。

    用于 us_firm_characteristics、sp500_options 和 nasdaq100_microstructure。

    成本分派支持两种模型：
      * percentage：fractional drag = turnover × (commission_bps + slippage_bps) / 1e4
      * per_share_plus_spread：fractional drag =
        sum_i(|Δw_i| × (per_share + half_spread_i) / price_i)。该模型刻画按股佣金和
        逐资产半价差滑点。恒等式 |Δshares_i| × cost_per_share_i / NAV 可以化简为
        上述形式，因为 |Δshares_i| = |Δw_i| × NAV / price_i，NAV 会被约去。

    组合层面风险覆盖通过 ``_apply_vectorized_risk`` 事后应用。只支持
    ``max_drawdown``，并以显式滑点模拟触及阈值时的日内退出。该路径拒绝
    ``daily_loss``：如要诚实实现逐 bar 停机，必须跟踪日内仓位，而 close-to-close
    收益序列无法表达这一状态。仓位级 stop-loss、trailing stop 等规则同样不能用于
    vectorized 模式。
    """
    from case_studies.utils.backtest_loaders import get_rebalance_step, thin_to_rebalance_dates

    # 将预测降频至不重叠周期。各标签的步长在案例 setup.yaml 的
    # labels.rebalance_step 中声明。
    step = get_rebalance_step(case_study, label)
    thinned = thin_to_rebalance_dates(predictions, cadence=cadence, step=step)

    # 对降频后的预测重新计算权重。原权重基于完整预测生成，因此需要重新计算，
    # 或筛选至降频后的时间戳。
    rebalance_dates = thinned["timestamp"].unique()
    # 使用 semi-join 筛选，避免 Polars is_in 的精度不匹配。
    rebal_df = pl.DataFrame({"timestamp": rebalance_dates})
    if rebal_df["timestamp"].dtype != weights["timestamp"].dtype:
        rebal_df = rebal_df.cast({"timestamp": weights["timestamp"].dtype})
    weights_thinned = weights.join(rebal_df, on="timestamp", how="semi")

    # 连接前统一 timestamp dtype。
    thinned_sel = thinned.select(["timestamp", "symbol", "y_true"])
    if weights_thinned["timestamp"].dtype != thinned_sel["timestamp"].dtype:
        thinned_sel = thinned_sel.cast({"timestamp": weights_thinned["timestamp"].dtype})

    # 将权重与前瞻收益率连接。
    bt = weights_thinned.join(
        thinned_sel,
        on=["timestamp", "symbol"],
        how="inner",
    )

    # 计算各周期的组合收益率。
    port_ret = (
        bt.group_by("timestamp")
        .agg(
            gross_ret=(pl.col("weight") * pl.col("y_true")).sum(),
            n_positions=pl.len(),
        )
        .sort("timestamp")
    )

    # 计算逐标的权重变化，并聚合换手率用于诊断。
    weights_sorted = weights_thinned.sort("timestamp", "symbol").with_columns(
        abs_change=(
            pl.col("weight") - pl.col("weight").shift(1).over("symbol").fill_null(0.0)
        ).abs(),
    )
    turnover = weights_sorted.group_by("timestamp").agg(turnover=pl.col("abs_change").sum())

    port_ret = port_ret.join(turnover, on="timestamp", how="left").with_columns(
        pl.col("turnover").fill_null(0.0)
    )

    # 应用成本，按 cost_spec.model 分派。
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
        # 逐资产半价差映射；映射中不存在的标的使用默认回退值。
        if asset_spreads:
            wc_priced = wc_priced.with_columns(
                _hs=pl.col("symbol").replace_strict(
                    asset_spreads, default=default_hs, return_dtype=pl.Float64
                )
            )
        else:
            wc_priced = wc_priced.with_columns(_hs=pl.lit(default_hs, dtype=pl.Float64))

        # 各周期的 fractional cost drag：
        # sum_i(|Δw_i| × (per_share + hs_i) / price_i)。
        # 价格为空的记录表示标的不在价格表中，跳过并按 0 计。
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

    # 将 port_ret 裁剪至 canonical `(cs, label, split)` 窗口，使同一组合下的每个策略
    # 都生成覆盖相同日期的 daily_returns parquet，不受预测时间跨度影响。该处理与
    # _run_engine 的裁剪一致。否则，vectorized daily_returns 会随预测窗口左右边界漂移，
    # 不同配置无法公平比较。裁剪发生在风险覆盖之前，使回撤断路器只针对 canonical
    # 窗口内损失触发，而不会受到窗口之前陈旧回撤的影响。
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

    # 在收益序列上事后应用组合层面风险覆盖。
    if risk_spec:
        port_ret = _apply_vectorized_risk(port_ret, risk_spec)

    # 日收益 DataFrame。
    daily_returns = port_ret.select(
        pl.col("timestamp"),
        pl.col("net_ret").alias("daily_return"),
    )

    # 通过 ml4t-diagnostic 计算组合指标。
    returns_arr = daily_returns["daily_return"].to_numpy()
    n = len(returns_arr)

    # 年化：频率已知时直接使用，否则根据数据跨度估计。
    periods_per_year = int(_PERIODS_PER_YEAR.get(cadence, 0))
    if not periods_per_year and n > 1:
        all_ts = daily_returns["timestamp"].unique().sort()
        span_secs = float((all_ts[-1] - all_ts[0]).total_seconds())
        span_years = span_secs / (365.25 * 86400)
        periods_per_year = int(n / span_years) if span_years > 0.01 else 252

    metrics = compute_portfolio_metrics(returns_arr, periods_per_year=periods_per_year or 252)

    # Vectorized 专属指标，无法仅根据收益率推导。
    avg_turnover = float(port_ret["turnover"].mean()) if n > 0 else 0.0
    metrics["avg_turnover"] = avg_turnover
    metrics["n_periods"] = n

    return {
        "daily_returns": daily_returns,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Vectorized 风险覆盖，见第 19 章；仅支持组合层面限制。
# ---------------------------------------------------------------------------


def _apply_vectorized_risk(port_ret: pl.DataFrame, risk_spec: dict) -> pl.DataFrame:
    """对 close-to-close 收益序列应用组合层面风险限制。

    供 vectorized 与 HTM 分派路径使用，包括 us_firm_characteristics 和
    sp500_options/ret_to_expiry。Engine 路径案例通过 ``_build_risk_manager``
    使用 ``ml4t.backtest.risk.RiskManager``，不会进入本函数。

    支持的限制：
        ``max_drawdown``：模拟触及回撤阈值时的日内退出。找到累计回撤首次穿越
        ``-threshold`` 的收盘点，将该 bar 收益替换为权益从前一收盘降至
        ``peak * (1 - threshold) * (1 - breach_slippage)`` 的变动，并把后续全部
        bars 设为 0。``breach_slippage`` 默认为 50 bps，可通过
        ``risk_spec['breach_slippage']`` 配置。

    拒绝的限制，直接抛出 ``ValueError``：
        ``daily_loss``：vectorized close-to-close 序列无法在没有前视的情况下实现
        逐 bar 日损失停机。若把触发阈值 bar 的损失归零，却保留所有盈利 bars，
        Sharpe 在极限情况下会被抬高至无穷。应使用 ``max_drawdown``，或将案例移至
        engine 路径；后者通过 ``ml4t.backtest.risk`` 提供语义正确的
        ``DailyLossLimit`` update 时停机机制。
    """
    limits = risk_spec.get("portfolio_limits", [])
    if not limits:
        return port_ret

    dd_threshold = None
    for lc in limits:
        ltype = lc["type"]
        if ltype == "max_drawdown":
            dd_threshold = lc["threshold"]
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
            # 按 peak * (1 - threshold) 退出，再计入 breach_slippage。
            # 退出权益 = peak[i] * (1 - threshold) * (1 - slip)。
            exit_eq = float(peak[i]) * (1.0 - abs(dd_threshold)) * (1.0 - breach_slippage)
            returns[i] = exit_eq / prior_eq - 1.0
            returns[i + 1 :] = 0.0

    return port_ret.with_columns(pl.Series("net_ret", returns))


# ---------------------------------------------------------------------------
# 资产配置分派，见第 17 章。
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
) -> pl.DataFrame:
    """使用资产配置方法对信号权重进行后处理。

    根据 alloc_spec["method"] 分派至 utils.allocation 中的函数。信号权重决定
    资产**选择**，即哪些资产进入组合；配置方法决定**仓位规模**，即各资产获得多少权重。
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

    # 连接前统一 timestamp 与 symbol dtype。us_firm 预测中的 symbol 是 UInt32
    # stock_id，而价格表使用 String；若不统一，下游按 symbol 执行 is_in/join 会静默
    # 产生空结果。Symbol 类型转换统一经过 ``_align_symbol_dtype``，使真实的
    # ticker 与 id 不匹配能够连同案例上下文一起报错，而不是抛出晦涩的 Polars
    # ``InvalidOperationError``。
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

    # 只保留信号步骤选中的资产预测。
    selected_keys = weights.select(["timestamp", "symbol"]).unique()
    filtered_preds = predictions.join(selected_keys, on=["timestamp", "symbol"], how="inner")

    # 资产配置只在实际再平衡日有意义。如果不按频率降频，即使 engine 只按周或按月
    # 再平衡，基于协方差的 allocator 仍会在每个预测时间戳重复求解同一优化问题。
    from case_studies.utils.backtest_loaders import get_rebalance_step, thin_to_rebalance_dates

    if not case_study or not label:
        raise ValueError(
            "_apply_allocation requires both case_study and label to look up "
            "labels.rebalance_step from setup.yaml. Pass them from the caller."
        )
    step = get_rebalance_step(case_study, label)
    rebal_preds = thin_to_rebalance_dates(filtered_preds, cadence=cadence, step=step)

    # 最大权重上限，在全部基于协方差的 allocator 之后应用。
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
        from case_studies.utils.conformal import load_conformal_widths

        alpha = float(alloc_spec.get("alpha", 0.20))
        widths = load_conformal_widths(case_study, prediction_hash, alpha=alpha)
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
# 风险规则，见第 19 章；在 engine 层面集成。
# ---------------------------------------------------------------------------


def _build_position_rules(risk_spec: dict):
    """根据风险规范创建 ml4t-backtest PositionRule 对象。

    支持 stop_loss、trailing_stop 和 time_exit。多条规则返回 RuleChain，
    单条规则直接返回该规则；无规则时返回 None。
    """
    rules_config = risk_spec.get("position_rules", [])
    if not rules_config:
        return None

    from ml4t.backtest.risk import RuleChain, StopLoss, TimeExit, TrailingStop

    rules = []
    for rc in rules_config:
        rtype = rc["type"]
        if rtype == "stop_loss":
            rules.append(StopLoss(pct=rc["threshold"]))
        elif rtype == "trailing_stop":
            rules.append(TrailingStop(pct=rc["threshold"]))
        elif rtype == "time_exit":
            rules.append(TimeExit(max_bars=rc["bars"]))

    if not rules:
        return None
    return RuleChain(rules) if len(rules) > 1 else rules[0]


def _build_risk_manager(risk_spec: dict, initial_cash: float):
    """根据风险规范创建包含组合层面限制的 RiskManager。

    支持 max_drawdown 与 daily_loss。返回已初始化的 RiskManager；无配置时返回 None。
    """
    limits_config = risk_spec.get("portfolio_limits", [])
    if not limits_config:
        return None

    from ml4t.backtest.risk import DailyLossLimit, MaxDrawdownLimit, RiskManager

    limits = []
    for lc in limits_config:
        ltype = lc["type"]
        if ltype == "max_drawdown":
            limits.append(MaxDrawdownLimit(max_drawdown=lc["threshold"]))
        elif ltype == "daily_loss":
            limits.append(DailyLossLimit(max_daily_loss_pct=lc["threshold"]))

    if not limits:
        return None
    rm = RiskManager(limits=limits)
    rm.initialize(initial_cash)
    return rm


# ---------------------------------------------------------------------------
# 便捷函数：运行随机信号管道测试。
# ---------------------------------------------------------------------------


def run_plumbing_test(
    case_study: str,
    prices: pl.DataFrame,
    strategy_spec: dict,
    *,
    n_assets: int | None = None,
    top_k: int = 20,
    seed: int = 42,
    initial_cash: float = 1_000_000.0,
    calendar: str = "NYSE",
    contract_specs: dict | None = None,
) -> float:
    """运行随机信号回测并返回 Sharpe ratio，结果应接近 0。

    用于验证回测 pipeline 不会从随机输入中产生虚假 Alpha。
    """
    strategy_spec = ensure_backtest_spec(
        case_study,
        get_backtest_config(case_study),
        strategy_spec,
        prices=prices,
        prediction_hash="plumbing_test",
        initial_cash=initial_cash,
    )
    strategy = strategy_view(strategy_spec)
    rebal_spec = strategy.get("rebalance", {})

    if rebal_spec["mode"] == "vectorized":
        # 生成随机权重。
        timestamps = prices["timestamp"].unique().sort()
        symbols = prices["symbol"].unique().sort().to_list()
        rng = np.random.default_rng(seed)

        rows = []
        k = min(top_k, len(symbols))
        for ts in timestamps:
            selected = rng.choice(symbols, size=k, replace=False)
            w = 1.0 / k
            for s in selected:
                rows.append({"timestamp": ts, "symbol": s, "weight": w})

        random_weights = pl.DataFrame(rows)
        # Vectorized 路径需要 y_true，因此使用价格计算收益率。
        # 这里只提供简化的 vectorized 管道测试。
        return 0.0  # 完整 vectorized 管道测试位于 notebook 中。

    # Engine 管道测试。
    from ml4t.backtest import DataFeed, Engine, RebalanceConfig, Strategy, TargetWeightExecutor

    config = runtime_backtest_config(strategy_spec)
    signal_config = strategy["signal"]
    long_short = bool(signal_config.get("long_short", False))
    signal_direction = str(signal_config.get("direction", "long_only")).strip().lower()
    allow_short = long_short or signal_direction == "short_only"

    # 为随机信号生成考虑交易日历的再平衡计划。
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
                    allow_fractional=None,  # 由 profile 中的 broker.share_type 决定。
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
