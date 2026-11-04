from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    declared_rebalance_step,
    declares_rebalance_step,
)
from case_studies.utils.backtest_loaders import BacktestConfig as CaseStudyBacktestConfig
from utils.paths import get_case_study_dir

try:
    from ml4t.backtest import BacktestConfig as EngineBacktestConfig
except (ImportError, ModuleNotFoundError):  # pragma: no cover - import depends on env
    EngineBacktestConfig = None


# token 指明信号在哪根 bar 上成交，而不是 bar 内采用什么价格。这里每个映射到 "next_bar" 的选项，
# 都会在决策 bar 之后的下一根 bar 成交；具体采用哪个价格取决于数据集。`NEXT_SESSION_CLOSE` 对应
# `sp500_options`：其 AlgoSeek 期权链每天每份合约只有一个收盘时段报价，没有开盘价，因此下一根
# bar 唯一可用的价格就是收盘价。
_EXECUTION_MODE_BY_DELAY = {
    "NEXT_BAR_OPEN": "next_bar",
    "NEXT_SESSION_CLOSE": "next_bar",
    "MONDAY_OPEN": "next_bar",
    "1_BAR": "next_bar",
    "AT_FUNDING_TIMESTAMP": "same_bar",
}


def traded_universe_declaration(prices: pl.DataFrame) -> dict[str, Any]:
    """描述一次运行可持有的标的集合，供调用方写入 spec。

    ``MAX_SYMBOLS`` 只缩减价格面板，并不会影响其他内容。在引擎路径上，它会限制运行可交易的标的，
    因为引擎无法成交没有价格的标的；在向量化路径上，它没有限制作用，因为
    ``gross_ret = weight * y_true`` 根据预测计算，而 ``prices`` 只提供再平衡日历。无论哪条路
    径，这项缩减都没有进入 ``backtest_hash``，因此对同一组预测进行缩减和使用完整面板的运行
    会得到相同哈希，后一次运行还会复用前一次结果。实测数据来自 us_firm_characteristics/11_backtest，
    日期为 2026-08-24：8 组预测 x 4 种方案，分别采用 300 个和 3,708 个标的；32 次回测的 Sharpe、
    CAGR 和回撤逐位完全相同。

    声明中保存排序后标的列表的摘要，而不是标的数量，因为 ``{A, B}`` 和 ``{A, C}`` 都有两个
    标的，但代表不同的投资组合。声明写入 ``strategy.signal``，并由整个字段参与哈希。因此，
    声明此项的调用方会获得独立身份，既不会复用完整标的池运行的结果，其结果也不会被完整标的池
    运行复用。``run_backtest`` 通过 ``apply_traded_universe`` 读取该声明：它会校验传入面板是
    否与摘要匹配，并据此缩减预测，因此两条执行路径上的实际交易标的都与运行身份声明一致。

    仅当面板经过有意缩减时才调用此函数。未声明标的集合的调用方会生成与新增此键之前逐字节相同
    的 spec，因此每项已注册回测仍保留原有身份。
    """
    from case_studies.utils.registry.specs import canonical_json, compute_hash

    if "symbol" not in prices.columns:
        raise ValueError(
            "traded_universe_declaration needs a 'symbol' column on the price panel; "
            f"got columns={list(prices.columns)}"
        )
    symbols = sorted(prices.get_column("symbol").drop_nulls().unique().to_list())
    if not symbols:
        raise ValueError("traded_universe_declaration was handed an empty price panel")
    return {
        "n_symbols": len(symbols),
        "digest": compute_hash(canonical_json({"symbols": symbols})),
    }


def prediction_age_declaration(
    *, max_age_sessions: int, dropped: int, kept: int, symbols_dropped: int
) -> dict[str, Any]:
    """描述实际移除了行的预测年龄上限，供调用方写入 spec。

    这是 :func:`traded_universe_declaration` 的配套函数，用来解决同一类身份问题。通过向后 as-of
    连接将预测对齐到更粗的 bar 时，如果某标的的序列已经结束，面板仍会沿用该标的最后一个分数；
    限制预测年龄会改变回测输入，但 ``prediction_hash`` 和策略 spec 保持不变。因此，有年龄上限
    和没有上限的运行会得到相同哈希，后一次还会复用前一次的结果。在 `nasdaq100_microstructure/17_costs`
    上实测：30 分钟频率下，该上限从对齐后的 303,641 行中移除了 19,667 行。

    声明中同时记录上限和计数，而不是只记录上限，因为两个运行即使声明相同上限，移除的行也可能
    不同：每次重新拟合后，背后的预测集都会变化；若某次运行中的标的更早退出，其投资组合在同一
    容差下也不同。

    仅当上限实际移除了数据时才声明。若没有删除任何行，调用方传入 ``None``，生成的 spec 就与新
    增该键之前逐字节相同，因此每项已注册回测仍保留原有身份。
    """
    if dropped <= 0:
        raise ValueError(
            "prediction_age_declaration is for a bound that removed rows; a bound that "
            "removed none must declare nothing, so the run keeps the identity it had."
        )
    return {
        "max_age_sessions": int(max_age_sessions),
        "dropped": int(dropped),
        "kept": int(kept),
        "symbols_dropped": int(symbols_dropped),
    }


def resolve_execution_mode(fill_timing: str):
    """将 fill_timing 字符串映射为 ExecutionMode 枚举。

    遇到未知 token 时抛出 ValueError，不会静默降级。
    """
    from ml4t.backtest import ExecutionMode

    token = fill_timing.upper().replace(" ", "_")
    mode_str = _EXECUTION_MODE_BY_DELAY.get(token)
    if mode_str is None:
        raise ValueError(
            f"Unknown execution delay '{fill_timing}'. "
            f"Known values: {sorted(_EXECUTION_MODE_BY_DELAY.keys())}"
        )
    return ExecutionMode.NEXT_BAR if mode_str == "next_bar" else ExecutionMode.SAME_BAR


def preset_path(case_study: str) -> Path:
    """返回纳入源码控制的回测预设路径。

    始终从源码仓库读取（不使用 ML4T_OUTPUT_DIR），因为 config/backtest/base.yaml 是已提交的源码，
    而不是运行时数据。
    """
    from utils.paths import get_case_study_source_dir

    return get_case_study_source_dir(case_study) / "config" / "backtest" / "base.yaml"


def load_backtest_preset(case_study: str) -> dict[str, Any]:
    path = preset_path(case_study)
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Backtest preset at {path} must be a mapping")
    return data


def _infer_data_frequency(cadence: str) -> str:
    token = cadence.lower()
    if "15" in token:
        return "15m"
    if "30" in token:
        return "30m"
    if "1_hour" in token or "hourly" in token or token == "1h":
        return "1h"
    if "8_hour" in token or "funding" in token:
        return "irregular"
    return "daily"


def _build_feed_spec(
    case_study: str,
    prices: pl.DataFrame,
    case_config: CaseStudyBacktestConfig,
) -> dict[str, Any]:
    columns = set(prices.columns)
    feed = {
        "timestamp_col": "timestamp",
        "entity_col": "symbol",
        "open_col": "open" if "open" in columns else None,
        "high_col": "high" if "high" in columns else None,
        "low_col": "low" if "low" in columns else None,
        "close_col": "close" if "close" in columns else None,
        "price_col": "price" if "price" in columns else ("close" if "close" in columns else None),
        "volume_col": "volume" if "volume" in columns else None,
        "bid_col": "bid" if "bid" in columns else None,
        "ask_col": "ask" if "ask" in columns else None,
        "mid_col": "mid" if "mid" in columns else None,
        "calendar": case_config.calendar,
        "data_frequency": _infer_data_frequency(case_config.cadence),
        "timezone": "UTC",
    }
    if case_study in {"sp500_options", "sp500_equity_option_analytics"}:
        feed["bar_type"] = "quote"
    return {k: v for k, v in feed.items() if v is not None}


def build_resolved_backtest_config(
    case_study: str,
    case_config: CaseStudyBacktestConfig,
    strategy_spec: dict[str, Any],
    *,
    prices: pl.DataFrame,
    initial_cash: float,
) -> EngineBacktestConfig:
    if EngineBacktestConfig is None:  # pragma: no cover - import depends on env
        raise ImportError("ml4t-backtest is required for backtest preset resolution")

    preset = deepcopy(load_backtest_preset(case_study))
    preset.setdefault("account", {})
    preset.setdefault("execution", {})
    preset.setdefault("commission", {})
    preset.setdefault("slippage", {})
    preset.setdefault("cash", {})
    preset.setdefault("calendar", {})
    preset.setdefault("position_sizing", {})

    fill_timing = strategy_spec.get("execution", {}).get(
        "fill_timing"
    ) or case_config.execution_delay.upper().replace(" ", "_")
    execution_mode = _EXECUTION_MODE_BY_DELAY.get(fill_timing, "next_bar")
    signal_spec = strategy_spec.get("signal", {})
    signal_direction = str(signal_spec.get("direction", "long_only")).strip().lower()
    allow_short = bool(signal_spec.get("long_short", case_config.long_short)) or (
        signal_direction == "short_only"
    )

    preset["account"]["allow_short_selling"] = allow_short
    preset["execution"]["execution_mode"] = execution_mode
    preset["cash"]["initial"] = float(initial_cash)

    costs = strategy_spec.get("costs", {})
    cost_model = costs.get("model", "percentage")

    if cost_model == "percentage":
        commission_bps = float(costs.get("commission_bps", case_config.commission_bps))
        slippage_bps = float(costs.get("slippage_bps", case_config.slippage_bps))
        preset["commission"]["model"] = "percentage"
        preset["commission"]["rate"] = commission_bps / 10_000.0
        preset["slippage"]["model"] = "percentage"
        preset["slippage"]["rate"] = slippage_bps / 10_000.0
    elif cost_model == "per_share_plus_spread":
# 符合 IB 风格的现实股票成本：按股收取佣金、按整股确定仓位、滑点按每股美元金额计入半个点差。
# 各资产点差既可直接提供（setup.yaml 中的 asset_spreads 字典），也可使用根据报价数据测得的
# parquet 产物（asset_spreads_source）。
        preset["commission"]["model"] = "per_share"
        preset["commission"]["per_share"] = float(costs["per_share"])
        preset["commission"]["minimum"] = float(costs.get("minimum", 0.35))

# 当 execution_price 为 quote_side 时，成交价已经包含相对于中间价的买卖报价半点差
# （FillEngine 通过 broker.QUOTE_SIDE 为 BUY 返回 ask、为 SELL 返回 bid）。若再将同一测得的半点差
# 接入滑点层，就会重复收取点差。此时应将滑点层设为零；按股佣金仍独立计收。
        execution_price = preset.get("execution", {}).get("execution_price")
        if execution_price == "quote_side":
            preset["slippage"]["model"] = "percentage"
            preset["slippage"]["rate"] = 0.0
        else:
            preset["slippage"]["model"] = "spread"
            preset["slippage"]["spread_convention"] = costs.get("spread_convention", "half_spread")

            spread_by_asset: dict[str, float] = {}
            asset_spreads_source = costs.get("asset_spreads_source")
            if asset_spreads_source:
                spreads_path = get_case_study_dir(case_study, create=False) / asset_spreads_source
                spread_col = costs.get("asset_spreads_column", "median_half_spread_usd")
                spreads_df = pl.read_parquet(spreads_path)
                spread_by_asset = dict(
                    zip(
                        spreads_df["symbol"].to_list(),
                        [float(x) for x in spreads_df[spread_col].to_list()],
                    )
                )
            elif "asset_spreads" in costs:
                spread_by_asset = {str(k): float(v) for k, v in costs["asset_spreads"].items()}
            if spread_by_asset:
                preset["slippage"]["spread_by_asset"] = spread_by_asset
            if "default_half_spread_usd" in costs:
                preset["slippage"]["spread"] = float(costs["default_half_spread_usd"])
    else:
        raise ValueError(
            f"Unknown costs.model {cost_model!r}. Supported: 'percentage', 'per_share_plus_spread'."
        )

# share-type 经由 case_config 从 setup.yaml::execution.share_type 读取，不会按成本模型分支硬编码。
# 若 case_config.share_type 仍为默认占位值，则回退使用预设 JSON 中的值（如果有）。
    share_type = getattr(case_config, "share_type", None)
    if share_type:
        preset["position_sizing"]["share_type"] = share_type

    preset["calendar"]["calendar"] = case_config.calendar
    preset["calendar"].setdefault("data_frequency", _infer_data_frequency(case_config.cadence))
    derived_feed = _build_feed_spec(case_study, prices, case_config)
    explicit_feed = preset.get("feed", {})
    preset["feed"] = {
        **derived_feed,
        **{k: v for k, v in explicit_feed.items() if v is not None},
    }

    metadata = dict(preset.get("metadata", {}))
    metadata.update(
        {
            "case_study": case_study,
            "chapter": strategy_spec.get("chapter"),
            "cadence": strategy_spec.get("execution", {}).get("cadence", case_config.cadence),
            "fill_timing": fill_timing,
            "preset_path": str(preset_path(case_study)),
            "signal_direction": signal_direction,
        }
    )
    preset["metadata"] = metadata

    return EngineBacktestConfig.from_dict(preset, preset_name=preset_path(case_study).stem)


def _serialize_backtest_config(config: EngineBacktestConfig | dict[str, Any]) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    return dict(config)


def runtime_backtest_config(spec: dict[str, Any]) -> EngineBacktestConfig:
    if EngineBacktestConfig is None:  # pragma: no cover - import depends on env
        raise ImportError("ml4t-backtest is required for backtest config resolution")
    runtime = EngineBacktestConfig.from_dict(spec["backtest_config"])
    spec["_runtime_backtest_config"] = runtime
    return runtime


# 需要限制交易时段的日历（删除交易时段外的 bar，例如 CME 周六的 bar）。此规则与 backtest_runner._run_engine 中的规则
# 一致；在构建 spec 时应用，以使计划阶段的哈希与已注册哈希一致。
SESSION_ENFORCED_CALENDARS = frozenset({"CME", "us_futures"})


def apply_calendar_session_enforcement(config: EngineBacktestConfig, calendar: str | None) -> None:
    """当 ``calendar`` 要求强制限制交易时段时，在 ``config`` 中设置 ``enforce_sessions=True``。

    否则，``ensure_backtest_spec`` 会在计划阶段生成 ``enforce_sessions=False`` 的 spec，而
    ``_run_engine`` 随后会将同一个 runtime 改为 ``True``，破坏 ``_runtime_backtest_config``
    哈希的稳定性。
    """
    if calendar in SESSION_ENFORCED_CALENDARS:
        config.enforce_sessions = True


def serializable_backtest_spec(spec: dict[str, Any]) -> dict[str, Any]:
    clean = deepcopy(spec)
    clean.pop("_runtime_backtest_config", None)
    if "backtest_config" in clean:
        clean["backtest_config"] = _serialize_backtest_config(clean["backtest_config"])
    return clean


def is_backtest_spec(spec: dict[str, Any]) -> bool:
    """若 ``spec`` 已采用规范形式（含 ``strategy`` 和 ``backtest_config``），则返回 True。"""
    return spec.get("version") == 2 and "strategy" in spec and "backtest_config" in spec


def ensure_backtest_spec(
    case_study: str,
    case_config: CaseStudyBacktestConfig,
    strategy_spec: dict[str, Any],
    *,
    prices: pl.DataFrame,
    prediction_hash: str,
    initial_cash: float,
    traded_universe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将 ``strategy_spec`` 规范化为标准回测 spec。

    此操作具有幂等性：若 ``strategy_spec`` 已经是规范形式，则返回它并刷新
    ``_runtime_backtest_config``。否则，将扁平的 strategy_spec（包含 ``signal``、
    ``execution``、``costs`` 等区块）映射到规范封装结构：
    ``strategy.{signal, rebalance, allocation, risk}``，以及解析后的 ``backtest_config`` 区块。

    再平衡阈值（``min_weight_change``、``min_trade_value``）始终写入
    ``strategy.rebalance``：若 ``execution.*`` 中提供了阈值，就从该处读取；否则从
    ``case_config`` 读取（阈值来源于 ``setup.yaml::backtest.rebalance.default``）。

    ``traded_universe`` 与 ``build_backtest_spec`` 接受的声明相同，原因和规则也相同：价格面板
    经有意缩减时，通过 ``traded_universe_declaration`` 构建此声明，并将其写入整个参与哈希的
    ``strategy.signal`` 区块，使缩减情况进入 ``backtest_hash``，不再与相同预测的完整标的池运行
    得到相同哈希。无论是透传已有 spec 还是投影扁平 spec，都只在调用方声明时写入，因此所有现有
    调用点仍会产生逐字节相同的 spec，已注册的回测也不会更换身份。此处收到的新声明会覆盖正在
    规范化的 spec 中继承来的声明，因为本次运行拿到的面板才是它实际交易的标的集合；
    ``apply_traded_universe`` 随后会在运行器中校验该声明是否与面板相符。
    """
    if is_backtest_spec(strategy_spec):
        spec = deepcopy(strategy_spec)
        if case_study == "sp500_options":
            spec.setdefault("strategy", {}).setdefault("signal", {}).setdefault(
                "schedule_contract", SP500_OPTIONS_SCHEDULE_CONTRACT
            )
        spec.setdefault(
            "chapter", spec.get("backtest_config", {}).get("metadata", {}).get("chapter")
        )
# 确保再平衡阈值已填充；否则，未包含这些阈值的 spec 会在读取
# `rebalance_spec["min_weight_change"]` 时触发 KeyError。
        rb = spec.setdefault("strategy", {}).setdefault("rebalance", {})
        rb.setdefault("min_weight_change", float(getattr(case_config, "min_weight_change", 0.005)))
        rb.setdefault("min_trade_value", float(getattr(case_config, "min_trade_value", 100.0)))
        if traded_universe is not None:
            spec["strategy"].setdefault("signal", {})["traded_universe"] = deepcopy(traded_universe)
        if "backtest_config" in spec:
# 始终用调用方传入的参数覆盖 metadata.prediction_hash——spec 可能从另一次运行克隆而来
# （例如 Ch20 的留出集运行会复用验证集 rank-1 spec，但使用新的留出集 pred_hash），下游拆分判定
# 依赖 metadata 记录实际用于回测的预测集。
            metadata = spec["backtest_config"].setdefault("metadata", {})
            metadata["prediction_hash"] = prediction_hash
            runtime = EngineBacktestConfig.from_dict(spec["backtest_config"])
# 只有启用了交易时段限制的日历才会在此处实际修改 ``runtime``；对于其他日历，from_dict/to_dict 往返
# 只会静默地重新序列化，并可能扰动那些字典结构与数据类默认值不同的案例研究的哈希
# （例如将 None 规范化为 0、丢弃未知键等）。因此，仅在需要的案例研究中覆盖 ``backtest_config``。
            if case_config.calendar in SESSION_ENFORCED_CALENDARS:
                apply_calendar_session_enforcement(runtime, case_config.calendar)
# 重新序列化，使规范的 ``backtest_config`` 与 runtime 一致；将原始 metadata 合并回数据类序列化
# 结果，保留调用方提供的每个 metadata 键（数据类通常固定 schema 并丢弃未知键）。
                original_metadata = dict(metadata)
                rebuilt = runtime.to_dict()
                rebuilt_metadata = dict(rebuilt.get("metadata") or {})
                rebuilt_metadata.update(original_metadata)
                rebuilt["metadata"] = rebuilt_metadata
                spec["backtest_config"] = rebuilt
            spec["_runtime_backtest_config"] = runtime
        return spec

    execution = deepcopy(strategy_spec.get("execution", {}))
    rebalance = {
        "mode": execution.get("mode", "engine"),
        "cadence": execution.get("cadence", case_config.cadence),
        "min_weight_change": float(
            execution["min_weight_change"]
            if "min_weight_change" in execution
            else getattr(case_config, "min_weight_change", 0.005)
        ),
        "min_trade_value": float(
            execution["min_trade_value"]
            if "min_trade_value" in execution
            else getattr(case_config, "min_trade_value", 100.0)
        ),
    }
    if "step" in execution:
        rebalance["step"] = int(execution["step"])
    strategy = {
        "signal": deepcopy(strategy_spec.get("signal", {})),
        "rebalance": rebalance,
    }
    if case_study == "sp500_options":
        strategy["signal"].setdefault("schedule_contract", SP500_OPTIONS_SCHEDULE_CONTRACT)
    if traded_universe is not None:
        strategy["signal"]["traded_universe"] = deepcopy(traded_universe)
    if "allocation" in strategy_spec:
        strategy["allocation"] = deepcopy(strategy_spec["allocation"])
    if "risk" in strategy_spec:
        strategy["risk"] = deepcopy(strategy_spec["risk"])

    resolved_config = build_resolved_backtest_config(
        case_study,
        case_config,
        strategy_spec,
        prices=prices,
        initial_cash=initial_cash,
    )
    resolved_config.metadata["prediction_hash"] = prediction_hash
    apply_calendar_session_enforcement(resolved_config, case_config.calendar)
    resolved_config_dict = resolved_config.to_dict()

    return {
        "version": 2,
        "chapter": strategy_spec.get("chapter"),
        "preset_id": f"{case_study}:base",
        "strategy": strategy,
        "backtest_config": resolved_config_dict,
        "_runtime_backtest_config": resolved_config,
    }


_COST_PASSTHROUGH_KEYS = (
    "model",
    "per_share",
    "minimum",
    "max_pct",
    "asset_spreads_source",
    "asset_spreads_column",
    "asset_spreads",
    "default_half_spread_usd",
    "spread_convention",
)

SP500_OPTIONS_SCHEDULE_CONTRACT = "last_available_session_per_iso_week_v1"


def _costs_block_from_case_config(
    case_config: CaseStudyBacktestConfig,
) -> dict[str, Any]:
    """根据案例配置构建 strategy_spec.costs 区块。

    对默认的百分比模型，输出 bps 形式；对 per_share_plus_spread 模型，则透传 setup.yaml 中完整的
    costs schema，以便 build_resolved_backtest_config 进行分派。
    """
    raw_costs = getattr(case_config, "raw_costs", None) or {}
    cost_model = raw_costs.get("model", "percentage")
    if cost_model == "per_share_plus_spread":
        return {key: deepcopy(raw_costs[key]) for key in _COST_PASSTHROUGH_KEYS if key in raw_costs}
    return {
        "commission_bps": case_config.commission_bps,
        "slippage_bps": case_config.slippage_bps,
    }


def build_backtest_spec(
    case_study: str,
    case_config: CaseStudyBacktestConfig,
    *,
    prices: pl.DataFrame,
    prediction_hash: str,
    initial_cash: float,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    chapter: str | None = None,
    execution_mode: str | None = None,
    min_weight_change: float | None = None,
    min_trade_value: float | None = None,
    label: str | None = None,
    traded_universe: dict[str, Any] | None = None,
    prediction_age: dict[str, Any] | None = None,
) -> dict[str, Any]:
# 若案例研究为不同标签声明了不同频率，就必须告知此处正在为哪个标签构建 spec。
# 在此使用案例研究默认频率会使 spec 落在错误网格上，却仍按正确结果注册；此参数就是为避免该问题
# 而设，因此遇到这种情况应拒绝，而不是回退。未声明频率覆盖的案例研究不受影响。
    if getattr(case_config, "cadence_by_label", None) and not label:
        raise ValueError(
            f"{case_study} declares decision.cadence_by_label "
            f"({sorted(case_config.cadence_by_label)}) so build_backtest_spec needs a non-empty "
            "label=; "
            "pass the label this spec is being built for."
        )
# step 也采用同样的拒绝规则，原因更直接：只有标签解析出 step 时，下文才会写出它；而
    # `run_backtest` 会把声明的 step 加到收到的任何 spec 上。因此，这里未指定标签的调用不会构建出网格
# 错误的 spec，而是构建出一个哈希身份从未被任何运行注册过的 spec；调用方若预先计算其哈希并据此
# 判断是否跳过，就会发现所有已注册行都不存在。us_firm_characteristics 的实测结果是：共注册 2,276 条
# 基线回测记录，`11_backtest` 自身的跳过检查对其中 2,276 条全部判为不可见。
    if declares_rebalance_step(case_study) and not label:
        raise ValueError(
            f"{case_study} declares labels.rebalance_step, which is part of the backtest "
            "identity, so build_backtest_spec needs a non-empty label=; pass the label this "
            "spec is being built for. Without it the spec hashes to an identity no run "
            "registers."
        )
    resolved_signal = deepcopy(signal)
    if case_study == "sp500_options":
        resolved_signal.setdefault("schedule_contract", SP500_OPTIONS_SCHEDULE_CONTRACT)
# 经缩减的运行实际交易的标的集合，来自 `traded_universe_declaration`。它写入 signal 区块，因为该区块
# 整体参与哈希；这样无需另设一个需要同步维护的位置，缩减信息也能进入 `backtest_hash`。只有调用方
# 声明时才写入——与上文的 `cadence` 和 `step` 规则一致——因此完整标的池运行仍会生成与新增此参数
# 之前逐字节相同的 spec，每项已注册回测也保留其原有身份。
    if traded_universe is not None:
        resolved_signal["traded_universe"] = deepcopy(traded_universe)
# 预测年龄上限来自 `prediction_age_declaration`，遵循相同规则并写入同一区块，原因也相同：它会改变
# 运行所用的数据，但不改变 `prediction_hash`。若不记录这一项，对同一组预测使用上限和不设上限的
# 运行会得到相同哈希，后一次就会复用前一次结果。
    if prediction_age is not None:
        resolved_signal["prediction_age"] = deepcopy(prediction_age)

    strategy_spec: dict[str, Any] = {
        "signal": resolved_signal,
        "execution": {
# 使用 `VECTORIZED_CASE_STUDIES`，避免再次复制同一组集合。这里也曾单独列出成员，而两份列表由不同
# 代码读取：此处的列表决定 `backtest_runner` 中的分派逻辑，该常量决定四个风险管理笔记本中的
# `IS_VECTORIZED`。只在其中一处添加案例研究会让笔记本走错分支，却不会触发任何异常。
            "mode": (
                execution_mode
                if execution_mode is not None
                else "vectorized"
                if case_study in VECTORIZED_CASE_STUDIES
                else "engine"
            ),
            "engine_preset": "realistic",
# 若案例研究按标签声明频率，就使用该标签对应的频率。`cadence_for` 对未指定标签的调用方及未设置
    # 覆盖的标签返回案例研究默认值，因此未声明频率覆盖的案例研究仍会生成与新增此参数之前逐字节相同的 spec。
            "cadence": case_config.cadence_for(label),
# step 与频率共同决定哪些时段会被交易，因此也应纳入同一个运行身份。仅在案例研究声明 step 时写入；
# 未声明的案例研究仍会生成与新增此键之前逐字节相同的 spec，遵循上文 `cadence_for` 的同一规则。
            **(
                {"step": _step}
                if (_step := declared_rebalance_step(case_study, label)) is not None
                else {}
            ),
            "fill_timing": case_config.execution_delay.upper().replace(" ", "_"),
            "min_weight_change": (
                min_weight_change
                if min_weight_change is not None
                else getattr(case_config, "min_weight_change", 0.005)
            ),
            "min_trade_value": (
                min_trade_value
                if min_trade_value is not None
                else getattr(case_config, "min_trade_value", 100.0)
            ),
        },
        "costs": (
            deepcopy(costs) if costs is not None else _costs_block_from_case_config(case_config)
        ),
    }
    if chapter is not None:
        strategy_spec["chapter"] = chapter
    if allocation is not None:
        strategy_spec["allocation"] = deepcopy(allocation)
    if risk is not None:
        strategy_spec["risk"] = deepcopy(risk)
    return ensure_backtest_spec(
        case_study,
        case_config,
        strategy_spec,
        prices=prices,
        prediction_hash=prediction_hash,
        initial_cash=initial_cash,
    )


def clone_backtest_spec(spec: dict[str, Any]) -> dict[str, Any]:
    cloned = serializable_backtest_spec(spec)
    if is_backtest_spec(cloned):
        cloned["_runtime_backtest_config"] = EngineBacktestConfig.from_dict(
            cloned["backtest_config"]
        )
    return cloned


def set_backtest_costs_bps(
    spec: dict[str, Any],
    *,
    commission_bps: float,
    slippage_bps: float,
) -> dict[str, Any]:
    if not is_backtest_spec(spec):
        updated = deepcopy(spec)
        updated["costs"] = {
            "commission_bps": commission_bps,
            "slippage_bps": slippage_bps,
        }
        return updated

    updated = deepcopy(spec)
    bt_cfg = updated["backtest_config"]
    bt_cfg["commission"] = {
        "model": "percentage",
        "rate": commission_bps / 10_000.0,
    }
    bt_cfg["slippage"] = {
        "model": "percentage",
        "rate": slippage_bps / 10_000.0,
    }
    updated["_runtime_backtest_config"] = EngineBacktestConfig.from_dict(bt_cfg)
    return updated


def set_backtest_costs_per_share(
    spec: dict[str, Any],
    *,
    per_share: float,
    default_half_spread_usd: float,
    asset_spreads: dict[str, float] | None = None,
    spread_convention: str = "half_spread",
    minimum: float = 0.0,
) -> dict[str, Any]:
    """修改 spec，使其采用按股佣金和点差滑点。

    将引擎的佣金和滑点模型从 `percentage` 切换为 `per_share` / `spread`。原先使用百分比模型的
    spec 也可安全调用此函数，因为旧费率字段会被替换。成本敏感性扫描会在支持该方式的数据集案例
    研究中使用此函数，与 bps 方案并行评估按股佣金加点差的方案；这类数据集具备价格数据和整股
    交易语义。

    `minimum` 是每笔订单佣金的美元下限，默认值为 `0.0`（无下限）。传入 `minimum=0.35` 可匹配
    `build_resolved_backtest_config` 使用的 IBKR Pro 每笔订单下限。
    """
    if not is_backtest_spec(spec):
        updated = deepcopy(spec)
        updated["costs"] = {
            "model": "per_share_plus_spread",
            "per_share": float(per_share),
            "default_half_spread_usd": float(default_half_spread_usd),
            "asset_spreads": dict(asset_spreads or {}),
            "spread_convention": spread_convention,
            "minimum": float(minimum),
        }
        return updated

    updated = deepcopy(spec)
    bt_cfg = updated["backtest_config"]
    bt_cfg["commission"] = {
        "model": "per_share",
        "rate": 0.0,
        "per_share": float(per_share),
        "minimum": float(minimum),
        "per_trade": 0.0,
    }
    bt_cfg["slippage"] = {
        "model": "spread",
        "rate": 0.0,
        "spread": float(default_half_spread_usd),
        "spread_convention": spread_convention,
    }
    if asset_spreads:
        bt_cfg["slippage"]["spread_by_asset"] = {str(k): float(v) for k, v in asset_spreads.items()}
    bt_cfg.setdefault("position_sizing", {})["share_type"] = "integer"
    updated["_runtime_backtest_config"] = EngineBacktestConfig.from_dict(bt_cfg)
    return updated


def strategy_view(spec: dict[str, Any]) -> dict[str, Any]:
    return spec["strategy"] if is_backtest_spec(spec) else spec


def cost_view(spec: dict[str, Any]) -> dict[str, Any]:
    if not is_backtest_spec(spec):
        return spec.get("costs", {})
    cfg = spec.get("backtest_config", {})
    commission = cfg.get("commission", {})
    slippage = cfg.get("slippage", {})
    return {
        "commission_bps": round(float(commission.get("rate", 0.0)) * 10_000.0, 10),
        "slippage_bps": round(float(slippage.get("rate", 0.0)) * 10_000.0, 10),
    }
