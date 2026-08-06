"""第 16 至 20 章参数化回测的集中 sweep 配置。

第 16 至 19 章的 sweep 网格，包括入场方案、allocator、成本网格和风险控制，
按案例声明在各自 ``config/setup.yaml`` 的 ``backtest.sweep`` 下。
``load_sweep(case_study)`` 及 ``*_for`` / ``get_*`` 辅助函数读取该配置块，
并生成 dispatcher 所需形状的配置字典。不提供隐式后备值；配置块为必需项，
缺失时抛出 ``KeyError``。

用法：
    from case_studies.utils.sweep_config import (
        get_entry_schemes_for, get_top_k_values_for,
        get_allocators, get_cost_grid_bps,
        get_position_risk_controls, get_portfolio_risk_controls,
    )

    schemes = get_entry_schemes_for(
        "us_firm_characteristics", label="fwd_ret_1m",
        n_assets=2500, long_short=True,
    )
"""

from __future__ import annotations

import polars as pl
import yaml

# ---------------------------------------------------------------------------
# 使用 MAE/MFE 校准的风险控制（第 19 章）
# ---------------------------------------------------------------------------


def calibrate_trailing_stops(
    prices: pl.DataFrame,
    horizons: list[int] | None = None,
    percentiles: tuple[float, ...] = (10, 25),
    asset_col: str = "symbol",
    time_col: str = "timestamp",
    price_col: str = "close",
) -> list[dict]:
    """根据 MAE 分位数计算案例专用的 trailing stop 阈值。

    使用 ml4t-diagnostic excursion 模块分析价格在不同持有期限内通常出现的
    最大不利变动，再将 MAE 分位数转换为 trailing stop 阈值。

    参数:
        prices: 至少包含 [timestamp, symbol, close] 的长格式 DataFrame。
        horizons: 需要分析的 bar 期限。日频数据默认使用 [10, 20, 40]。
        percentiles: 转换为止损阈值的 MAE 分位数。默认 (10, 25)，分别对应较紧和
            中等阈值。
        asset_col: 资产标识列名。
        time_col: 时间戳列名。
        price_col: 收盘价列名。

    返回:
        风险控制字典列表，形状与 setup.yaml 中声明的
        ``backtest.sweep.risk_controls.position`` 条目一致。名称示例为
        ``trailing_mae_p10_h20``，表示 20-bar 期限上的第 10 百分位 MAE。
    """
    import numpy as np
    from ml4t.diagnostic.evaluation.excursion import analyze_excursions

    if horizons is None:
        horizons = [10, 20, 40]

    # 汇总全部资产，得到投资标的池层面的 excursion 轮廓
    # 键：(horizon, percentile)；值：逐资产 MAE 列表
    symbols = prices[asset_col].unique().to_list()
    mae_by_hp: dict[tuple[int, float], list[float]] = {
        (h, p): [] for h in horizons for p in percentiles
    }

    for sym in symbols:
        sym_prices = (
            prices.filter(pl.col(asset_col) == sym)
            .sort(time_col)
            .get_column(price_col)
            .drop_nulls()
        )
        if len(sym_prices) < max(horizons) + 10:
            continue

        result = analyze_excursions(
            sym_prices,
            horizons=horizons,
            percentiles=list(percentiles),
        )

        for h in horizons:
            if h not in result.statistics:
                continue
            stats = result.statistics[h]
            for p in percentiles:
                val = stats.mae_percentiles.get(p)
                if val is not None and not np.isnan(val):
                    mae_by_hp[(h, p)].append(abs(val))

    # 根据汇总后的 MAE 分位数构建校准 trailing stop 配置
    controls: list[dict] = []
    seen_thresholds: set[float] = set()

    for h in horizons:
        for p in percentiles:
            vals = mae_by_hp[(h, p)]
            if not vals:
                continue
            # 对全部资产取中位数，得到较稳健的投资标的池阈值
            threshold = float(np.median(vals))
            threshold = round(threshold, 3)
            if threshold <= 0 or threshold in seen_thresholds:
                continue
            seen_thresholds.add(threshold)
            pct_str = f"{threshold * 100:.1f}".replace(".", "p")
            controls.append(
                {
                    "name": f"trailing_mae_p{int(p)}_h{h}_{pct_str}pct",
                    "type": "trailing_stop",
                    "threshold": threshold,
                    "calibration": {"horizon": h, "percentile": p, "source": "mae"},
                }
            )

    # 按阈值排序，使 sweep 顺序便于阅读
    controls.sort(key=lambda c: c["threshold"])
    return controls


# ---------------------------------------------------------------------------
# 由 setup.yaml 驱动的 sweep 加载器（第 16 至 19 章）
# ---------------------------------------------------------------------------


def load_sweep(case_study: str) -> dict:
    """返回案例 setup.yaml 中的 ``backtest.sweep`` 配置块。

    该配置块按案例声明第 16 至 19 章的 sweep 网格，包括信号选择、allocator、
    成本网格和风险控制。缺失时抛出 ``KeyError``，不会回退到模块级常量。
    schema 参见 ``case_studies/us_firm_characteristics/config/setup.yaml``。
    """
    setup_path = _setup_path(case_study)
    setup = yaml.safe_load(setup_path.read_text())
    sweep = (setup.get("backtest") or {}).get("sweep")
    if sweep is None:
        raise KeyError(
            f"backtest.sweep missing from case_studies/{case_study}/config/"
            "setup.yaml — the Ch16-19 sweep grid must be declared explicitly. "
            "See case_studies/us_firm_characteristics/config/setup.yaml for "
            "the schema."
        )
    return sweep


def _setup_path(case_study: str):
    from utils import CASE_STUDIES_DIR

    return CASE_STUDIES_DIR / case_study / "config" / "setup.yaml"


def _load_setup(case_study: str) -> dict:
    return yaml.safe_load(_setup_path(case_study).read_text())


def get_execution_defaults(case_study: str) -> dict:
    """返回 setup.yaml 中的 ``execution:`` 配置块。

    这是 engine 级默认值 ``initial_cash``、``share_type``、
    ``allocator_lookback`` 的唯一事实来源。缺失时抛出 ``KeyError``；
    第 16 至 19 章 notebook 不得在本地声明 INITIAL_CASH 常量。
    """
    setup = _load_setup(case_study)
    block = setup.get("execution")
    if block is None:
        raise KeyError(
            f"execution: block missing from case_studies/{case_study}/config/"
            "setup.yaml — must declare initial_cash, share_type, allocator_lookback."
        )
    return block


def get_allocator_lookback(case_study: str) -> int:
    """返回案例级、以底层资产 bar 数计的 moment-based allocator lookback。

    读取 ``setup.yaml::execution.allocator_lookback``。统一应用到 inverse_vol、
    risk_parity、hrp、mvo_ledoit_wolf，使 allocator 比较聚焦于方法，而不是窗口选择。
    bar 数以 allocator 实际读取的价格 DataFrame 为准；即使按月再平衡，价格数据
    通常仍为日频。
    """
    exec_block = get_execution_defaults(case_study)
    lb = exec_block.get("allocator_lookback")
    if lb is None:
        raise KeyError(
            f"execution.allocator_lookback missing from case_studies/{case_study}/"
            "config/setup.yaml — required for moment-based allocators."
        )
    return int(lb)


_STAGE_DEFAULTS = {
    "signal": 0,  # 0 表示全部预测
    "allocation": 10,  # tier 拆分前 notebook 使用的旧版统一 allocator 键
    "allocation_cheap": 0,  # tier 拆分后，低成本 allocator 使用全部信号预测
    "allocation_expensive": 10,  # tier 拆分后，高成本 allocator 使用 signal Sharpe 前 10
    "cost_sensitivity": 1,  # 每个标签在 {signal+allocation} 中取前 1
    "risk_overlay": 1,  # 每个标签在 {signal+allocation} 中取前 1
}

_DEFAULT_EXPENSIVE_ALLOCATORS: tuple[str, ...] = ("risk_parity", "mvo_ledoit_wolf", "hrp")


def get_top_n_predictions(case_study: str, stage: str) -> int:
    """返回从上游阶段传给 ``stage`` 的前 N 项预测。

    读取 ``backtest.sweep.top_n_predictions[stage]``，并使用明确的后备规则。
    ``stage`` 必须属于 ``signal | allocation | allocation_cheap | allocation_expensive
    | cost_sensitivity | risk_overlay``。未知阶段名称抛出 ``ValueError`` 而不是
    ``KeyError``，使调用栈能区分阶段名拼写错误与 YAML 缺少键。
    """
    if stage not in _STAGE_DEFAULTS:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(_STAGE_DEFAULTS)}")
    block = load_sweep(case_study).get("top_n_predictions") or {}
    return int(block.get(stage, _STAGE_DEFAULTS[stage]))


def get_expensive_allocators_skip(case_study: str) -> bool:
    """返回第 17 章是否应跳过 MVO/HRP，供日内案例规避高成本计算。"""
    return bool(load_sweep(case_study).get("expensive_allocators_skip", False))


def get_expensive_allocators(case_study: str) -> tuple[str, ...]:
    """返回路由到 ``allocation_expensive`` tier 的 allocator 名称。

    读取 setup.yaml 中的 ``backtest.sweep.expensive_allocators``。若键缺失，即旧版
    setup.yaml 尚未拆分 tier，则回退到规范默认值
    ``(risk_parity, mvo_ledoit_wolf, hrp)``。不在该列表中的 allocator 会路由到
    ``allocation_cheap``，并使用 signal 阶段的全部预测。
    """
    block = load_sweep(case_study).get("expensive_allocators")
    if block is None:
        return _DEFAULT_EXPENSIVE_ALLOCATORS
    return tuple(str(a) for a in block)


def get_cost_grid_half_spread_usd(case_study: str) -> list[float]:
    """返回逐股成本状态 sweep 的 half-spread 网格，单位为 USD/股。

    供第 18 章成本敏感性分析使用，适用于声明成本模型为
    ``per_share_plus_spread`` 的案例，如 etfs、nasdaq100_microstructure。
    键缺失时返回空列表，表示该案例只使用 bps 网格这一项成本维度。
    """
    block = load_sweep(case_study).get("cost_grid_half_spread_usd")
    if block is None:
        return []
    return [float(v) for v in block]


def get_per_share_commission(case_study: str, default: float = 0.0035) -> float:
    """返回 ``costs.per_share`` 中的逐股佣金，单位为 USD/股。

    这是第 18 章逐股配套成本状态的唯一事实来源。若案例的主要成本模型为 bps，
    例如 sp500_equity_option_analytics，则可能没有 ``costs.per_share`` 键；
    此时返回 ``default``，即 IBKR Pro Tiered 最高档 0.0035 美元/股。本函数替代
    成本 notebook 中临时调用 ``open(setup.yaml)["costs"]["per_share"]`` 的方式。
    """
    costs = _load_setup(case_study).get("costs") or {}
    return float(costs.get("per_share", default))


def get_cadence_sweep(case_study: str) -> list[str]:
    """返回第 18 章 cadence × cost 热力图使用的备选 cadence 列表。

    读取 setup.yaml 中的 ``backtest.sweep.cadence_sweep``，供探索再平衡 cadence
    敏感性的案例使用，例如 nasdaq100_microstructure。键缺失时返回空列表，表示
    该案例不运行 cadence sweep。token 使用 engine 的 cadence 词表，例如
    ``15_minute``、``1_hour``。
    """
    block = load_sweep(case_study).get("cadence_sweep")
    if block is None:
        return []
    return [str(c) for c in block]


# 可识别日历的 allocator lookback 解析

# setup.yaml allocator 条目中可识别的日历 token。数值乘数取自 token 前缀，
# 例如 ``3M`` 表示 3 × month
_CALENDAR_UNITS_PER_YEAR = {
    "Y": 1,
    "M": 12,
    "W": 52,
    "D": None,  # 直接按 periods_per_year 处理，兼容日内频率
}


def _resolve_calendar_lookback(value, periods_per_year: float) -> int:
    """将 ``"3M"``、``"6M"``、``"1Y"`` token 转换为底层资产 bar 数。

    ``periods_per_year`` 解释为**每年价格数据 bar 数**，不是 Sharpe 年化期数。
    大多数案例中两者相同，因为底层价格为日频时都等于 252。allocator 读取原始
    ``prices`` DataFrame，其行频率是价格频率，不是再平衡频率；滚动波动率窗口
    以这些行计量。

    两种定义不一致的情况：
      - crypto_perps_funding：``evaluation.periods_per_year=365`` 是日频等价年化
        期数，但底层数据为 8 小时频率，每年 1095 根 bar。未来可通过案例级
        ``evaluation.bars_per_year`` 字段覆盖；在此之前，非日频底层案例应在
        setup.yaml 中直接填写 bar 数。
      - nasdaq100_microstructure：同样属于底层数据为日内频率的情况。

    整数值原样返回，用于兼容旧版 ``vol_window: 63``。
    """
    if isinstance(value, (int, float)):
        return int(value)
    if not isinstance(value, str):
        raise TypeError(
            f"lookback must be int or calendar string, got {type(value).__name__}: {value!r}"
        )
    token = value.strip().upper()
    if not token:
        raise ValueError(f"empty lookback string: {value!r}")
    unit = token[-1]
    if unit not in _CALENDAR_UNITS_PER_YEAR:
        raise ValueError(
            f"unsupported lookback unit {unit!r} in {value!r}; expected one of Y/M/W/D"
        )
    try:
        n = int(token[:-1])
    except ValueError as exc:
        raise ValueError(f"cannot parse lookback prefix in {value!r}") from exc
    units_per_year = _CALENDAR_UNITS_PER_YEAR[unit]
    if units_per_year is None:
        # D：直接使用 periods_per_year。这里假设 ppy 统计日频 bar；
        # 即使底层为日内频率，按日 MTM 评估的案例仍保持 ppy=252
        bars_per_unit = periods_per_year / 252.0
        return max(1, int(round(n * bars_per_unit)))
    bars_per_unit = periods_per_year / units_per_year
    return max(1, int(round(n * bars_per_unit)))


def _periods_per_year_for(case_study: str) -> float:
    setup = _load_setup(case_study)
    ppy = (setup.get("evaluation") or {}).get("periods_per_year")
    if ppy is None:
        raise KeyError(
            f"evaluation.periods_per_year missing from case_studies/{case_study}/"
            "config/setup.yaml — required for calendar-aware allocator lookbacks."
        )
    return float(ppy)


def get_entry_schemes_for(
    case_study: str,
    label: str,
    n_assets: int,
    long_short: bool,
) -> list[dict]:
    """根据 setup.yaml 生成 ``(case_study, label)`` 对应的第 16 章入场方案。

    读取以标签为键的
    ``backtest.sweep.{top_k_grid, percentile_grid, quantile_grid}``，按每个
    (axis × value) 生成一项方案，并根据 ``n_assets`` 过滤不可行组合。输出字典
    形状与第 16 章回测 notebook 的输入一致，每个 (axis, value) 对应一项方案。

    quantile 方案 ``quintile_long_short`` / ``decile_long_short`` 无论传入的
    ``long_short`` 参数为何，都设置 ``long_short=True``，因为其构造本身就是
    long-short。``long_short`` 只控制 top-k 与 percentile 方案的方向。

    若案例声明 ``backtest.sweep.signal_nasdaq100`` 配置块，即 nasdaq100 v4 slot
    机制 sweep，则追加该块生成的方案。cross-product 规则参见
    ``get_signal_nasdaq100_schemes_for``。
    """
    sweep = load_sweep(case_study)
    schemes: list[dict] = []

    top_k_by_label = sweep.get("top_k_grid") or {}
    pct_by_label = sweep.get("percentile_grid") or {}
    qnt_by_label = sweep.get("quantile_grid") or {}

    # 严格标签校验：若 YAML 声明了三个网格中的任意一个，但标签不在任何网格中，
    # 则抛出异常。若静默返回空方案列表，拼写错误的 LABEL Papermill 参数会在没有
    # 提示的情况下登记零次回测，因为第 16/13 章遍历方案的循环没有 else 分支。
    # 保留旧版“完全没有 backtest.sweep 配置块”的路径：三个网格均为空或缺失时，
    # 继续返回 []，使显式选择旧版 ``get_entry_schemes(...)`` 的调用方仍可工作
    any_grid_declared = (
        "top_k_grid" in sweep or "percentile_grid" in sweep or "quantile_grid" in sweep
    )
    label_known = label in top_k_by_label or label in pct_by_label or label in qnt_by_label
    if any_grid_declared and not label_known:
        raise KeyError(
            f"label {label!r} not declared in any of backtest.sweep.{{top_k_grid, "
            f"percentile_grid, quantile_grid}} for case_studies/{case_study}/"
            f"config/setup.yaml; known labels: top_k={sorted(top_k_by_label)}, "
            f"pct={sorted(pct_by_label)}, qnt={sorted(qnt_by_label)}"
        )

    for k in top_k_by_label.get(label, []):
        k = int(k)
        # k == n_assets 表示持有整个投资标的池，即等权 benchmark，而非预测驱动组合；
        # 为与 get_top_k_values_for 一致，应排除该值
        if k >= n_assets:
            continue
        schemes.append(
            {
                "name": f"ew_top{k}",
                "method": "equal_weight_top_k",
                "top_k": k,
                "long_short": long_short,
            }
        )

    for p in pct_by_label.get(label, []):
        p = float(p)
        schemes.append(
            {
                "name": f"cs_pct{int(p)}",
                "method": "cross_sectional_percentile",
                "percentile": p,
                "long_short": long_short,
            }
        )

    for n_q in qnt_by_label.get(label, []):
        n_q = int(n_q)
        if n_q == 5:
            name, method = "quintile_ls", "quintile_long_short"
        elif n_q == 10:
            name, method = "decile_ls", "decile_long_short"
        else:
            raise ValueError(
                f"quantile_grid only supports n_quantiles ∈ {{5, 10}}; "
                f"got {n_q} for label {label!r} in case_studies/{case_study}/"
                f"config/setup.yaml. The backtest dispatcher has no method for "
                f"q{n_q}_long_short."
            )
        if n_assets < 2 * n_q:
            continue
        schemes.append(
            {
                "name": name,
                "method": method,
                "n_quantiles": n_q,
                "long_short": True,
            }
        )

    # 配置块存在时，追加 nasdaq100 v4 slot 机制方案
    if "signal_nasdaq100" in sweep:
        schemes.extend(get_signal_nasdaq100_schemes_for(case_study, label, n_assets))

    return schemes


def get_signal_nasdaq100_schemes_for(
    case_study: str,
    label: str,
    n_assets: int,
) -> list[dict]:
    """将 ``backtest.sweep.signal_nasdaq100`` 配置块展开为入场方案。

    配置块结构如下；除特别说明外，所有键均为必需项::

        signal_nasdaq100:
          selection_method: [slot_persistent_signal_exit, eq_w_topk]
          long_q: [0.90, 0.95, 0.99]      # 仅 slot：入场分位数
          direction: [long_only, long_short]
          max_slots: [5, 10, 20]           # 仅 slot：并发持仓数
          hold_bars: [8, 16, 32]           # 仅 slot：最长持有期后备约束
          exit_signal_q: [null, 0.30, ...] # 仅 slot：持有阈值；null 表示关闭
          pred_freshness_max_min: 14       # 仅 slot：backward-asof 容忍范围
          bars_per_day_grid: [14]          # 仅 slot：执行频率
          top_k_grid: [5, 10, 20]          # 仅 eq_w_topk：top-k 持仓
          lookback_days: 21                # 仅 slot：滚动窗口深度

    slot 机制为单向，slot 账本不能同时做多和做空，因此删除 slot × long_short
    组合。eq_w_topk 通过规范 long_short 轴支持两个方向。

    每项方案的 ``name`` 由 cross-product 坐标生成，使 registry 各行可以区分。
    ``selection_method_config`` 的键会展开到方案字典中，使现有 14_backtest.py
    循环能够原样传给 ``run_backtest``。
    """
    sweep = load_sweep(case_study)
    block = sweep.get("signal_nasdaq100")
    if block is None:
        msg = (
            f"backtest.sweep.signal_nasdaq100 missing from "
            f"case_studies/{case_study}/config/setup.yaml"
        )
        raise KeyError(msg)

    methods = list(block.get("selection_method", []))
    if not methods:
        msg = (
            f"signal_nasdaq100.selection_method must list at least one method "
            f"for case_studies/{case_study}"
        )
        raise ValueError(msg)
    long_qs = [float(v) for v in block.get("long_q", [])]
    directions = list(block.get("direction", []))
    max_slots_grid = [int(v) for v in block.get("max_slots", [])]
    hold_bars_grid = [int(v) for v in block.get("hold_bars", [])]
    # 允许 exit_signal_q 为标量或 `null`，例如 ``exit_signal_q: null``，避免在远离
    # 配置读取位置的地方抛出难以定位的 ``list(None)`` TypeError
    raw_exit = block.get("exit_signal_q", [None])
    exit_qs = list(raw_exit) if isinstance(raw_exit, list) else [raw_exit]
    pred_freshness = block.get("pred_freshness_max_min")
    bpd_grid = [int(v) for v in block.get("bars_per_day_grid", [])]
    top_k_grid = [int(v) for v in block.get("top_k_grid", [])]
    lookback_days = int(block.get("lookback_days", 21))

    # 对未知方向、缺失或拼写错误的必需键显式失败。YAML 拼写错误，例如
    # ``max_slot:`` 或 ``bars_per_day:``，会使对应网格为空，进而让 cross-product
    # 静默收缩为零项方案并登记零次回测；严格标签校验正是为避免该失败模式
    _allowed_dirs = {"long_only", "short_only", "long_short"}
    bad_dirs = [d for d in directions if d not in _allowed_dirs]
    if bad_dirs:
        msg = (
            f"signal_nasdaq100.direction has unknown value(s) {bad_dirs} for "
            f"case_studies/{case_study}; allowed: {sorted(_allowed_dirs)}"
        )
        raise ValueError(msg)
    _required: dict[str, list] = {"direction": directions}
    if "slot_persistent_signal_exit" in methods:
        _required.update(
            long_q=long_qs, max_slots=max_slots_grid,
            hold_bars=hold_bars_grid, bars_per_day_grid=bpd_grid,
        )
    if "eq_w_topk" in methods:
        _required["top_k_grid"] = top_k_grid
    missing = sorted(k for k, v in _required.items() if not v)
    if missing:
        msg = (
            f"signal_nasdaq100 is missing/empty required key(s) {missing} for "
            f"case_studies/{case_study} given selection_method={methods}; "
            f"check for a YAML typo in the sweep block."
        )
        raise ValueError(msg)

    schemes: list[dict] = []
    for method in methods:
        n_before = len(schemes)
        if method == "slot_persistent_signal_exit":
            for long_q in long_qs:
                for direction in directions:
                    # slot 账本按构造即为单向：支持 long_only/short_only，
                    # 删除 long_short
                    if direction not in ("long_only", "short_only"):
                        continue
                    for max_slots in max_slots_grid:
                        if max_slots >= n_assets:
                            continue
                        for hold_bars in hold_bars_grid:
                            for exit_q in exit_qs:
                                exit_q_norm = None if exit_q is None else float(exit_q)
                                if exit_q_norm is not None and exit_q_norm >= long_q:
                                    continue
                                for bpd in bpd_grid:
                                    eq_tag = (
                                        "noexit"
                                        if exit_q_norm is None
                                        else f"q{int(exit_q_norm * 100):02d}"
                                    )
                                    name = (
                                        f"slot_{direction[0]}_lq{int(long_q * 100):02d}"
                                        f"_s{max_slots}_h{hold_bars}_{eq_tag}_b{bpd}"
                                    )
                                    schemes.append(
                                        {
                                            "name": name,
                                            "method": "slot_persistent_signal_exit",
                                            "long_q": long_q,
                                            "lookback_days": lookback_days,
                                            "bars_per_day": bpd,
                                            "max_slots": max_slots,
                                            "hold_bars": hold_bars,
                                            "exit_signal_q": exit_q_norm,
                                            "pred_freshness_max_min": pred_freshness,
                                            "direction": direction,
                                            "long_short": False,
                                        }
                                    )
        elif method == "eq_w_topk":
            for direction in directions:
                ls = direction == "long_short"
                for top_k in top_k_grid:
                    if top_k >= n_assets:
                        continue
                    dtag = "ls" if ls else direction[0]
                    schemes.append(
                        {
                            "name": f"ewtopk_{dtag}_k{top_k}",
                            "method": "equal_weight_top_k",
                            "top_k": top_k,
                            "long_short": ls,
                            "direction": "long_only" if ls else direction,
                        }
                    )
        else:
            msg = (
                f"signal_nasdaq100.selection_method has unknown method "
                f"{method!r} for case_studies/{case_study}; supported: "
                f"slot_persistent_signal_exit, eq_w_topk"
            )
            raise ValueError(msg)
        # 校验用于捕获“指定方法展开后为零项方案”的静默失败。例如 slot-only 配置只含
        # direction=[long_short]，会被 slot 删除；或所有网格值都因
        # max_slots/top_k >= n_assets 被过滤。此时应显式失败
        if len(schemes) == n_before:
            msg = (
                f"signal_nasdaq100 method {method!r} produced zero schemes for "
                f"case_studies/{case_study} (n_assets={n_assets}); every grid "
                f"combination was filtered out — check direction/max_slots/top_k."
            )
            raise ValueError(msg)
    return schemes


def get_top_k_values_for(
    case_study: str,
    label: str,
    n_assets: int,
) -> list[int]:
    """返回第 17 章用于 ``(case_study, label)`` 的 top-K 网格。

    过滤 k >= n_assets 的值，因为持有全部资产属于等权 benchmark，而非预测驱动组合。
    未声明 ``backtest.sweep.top_k_grid[label]`` 时抛出 ``KeyError``。
    """
    sweep = load_sweep(case_study)
    grid = (sweep.get("top_k_grid") or {}).get(label)
    if grid is None:
        raise KeyError(
            f"backtest.sweep.top_k_grid[{label!r}] not declared in "
            f"case_studies/{case_study}/config/setup.yaml"
        )
    return [int(k) for k in grid if int(k) < n_assets]


_MOMENT_ALLOCATORS = {"inverse_vol", "risk_parity", "hrp", "mvo_ledoit_wolf", "mvo"}
_LOOKBACK_KEYS = ("vol_window", "lookback")


def get_allocators(case_study: str) -> list[dict]:
    """返回第 17 章 allocator 配置，并从 setup.yaml 注入 lookback。

    每个字典都符合
    ``case_studies.utils.backtest_runner._apply_allocation``:
    所需的 ``{"method": str, ...kwargs}`` 形状。常用关键字参数包括
    ``vol_window``、``lookback``、``max_weight``。

    moment-based allocator（inverse_vol、risk_parity、hrp、mvo_ledoit_wolf）的
    ``vol_window``/``lookback`` 取自案例级 ``execution.allocator_lookback``。
    统一窗口可保证 allocator 之间可比。需要单项覆盖时仍支持日历字符串后备值
    ``"3M"``/``"6M"``，但标准路径使用案例级 lookback。

    setup.yaml 中的 ``name`` 键只用于便于阅读的元数据；此处将其删除，使 dispatcher
    接收稳定的 spec 形状，并保证 allocation 阶段 registry hash 可复现。
    """
    raw = load_sweep(case_study).get("allocators") or []
    cs_lookback = None
    if any(a.get("method") in _MOMENT_ALLOCATORS for a in raw):
        cs_lookback = get_allocator_lookback(case_study)
    ppy = _periods_per_year_for(case_study) if _needs_calendar_resolve(raw) else None
    resolved = []
    for entry in raw:
        out = {k: v for k, v in entry.items() if k != "name"}
        # 对没有单项显式覆盖值的 moment-based allocator 注入案例级 lookback
        if out.get("method") in _MOMENT_ALLOCATORS and cs_lookback is not None:
            if out["method"] in {"mvo", "mvo_ledoit_wolf"}:
                out.setdefault("lookback", cs_lookback)
            else:
                out.setdefault("vol_window", cs_lookback)
        # 根据 ppy 解析日历字符串覆盖值，例如 ``"3M"``
        for key in _LOOKBACK_KEYS:
            if key in out and isinstance(out[key], str):
                out[key] = _resolve_calendar_lookback(out[key], ppy)
        resolved.append(out)
    return resolved


def _needs_calendar_resolve(allocators: list[dict]) -> bool:
    return any(isinstance(a.get(k), str) for a in allocators for k in _LOOKBACK_KEYS)


def get_allocator_label(alloc: dict) -> str:
    """返回 allocator 字典的易读标签，即 ``alloc['method']``。"""
    return str(alloc.get("method", "unknown"))


def get_cost_grid_bps(case_study: str) -> list[float]:
    """返回第 18 章成本 sweep 网格，单位为 bps，合并佣金与滑点。"""
    return [float(c) for c in (load_sweep(case_study).get("cost_grid_bps") or [])]


def get_htm_cost_cascade(case_study: str) -> dict:
    """返回第 18 章 HTM cost-cascade 配置块，仅用于 sp500_options。

    该 cascade 调度 O'Donovan & Yu（2025）的持有至到期成本分析：只在入场时计入
    half-spread fraction，并可选择限制到流动性较好的投资标的池子集（rung-3）。
    配置块缺失时抛出 ``KeyError``。采用标准 bps 成本状态的案例应改用
    :func:`get_cost_grid_bps`。
    """
    block = load_sweep(case_study).get("htm_cost_cascade")
    if block is None:
        raise KeyError(
            f"backtest.sweep.htm_cost_cascade missing from "
            f"case_studies/{case_study}/config/setup.yaml — only the "
            f"HTM-cascade case studies (sp500_options) declare this block."
        )
    return block


def get_universe_filters_for(case_study: str) -> list[str | None]:
    """返回待 sweep 的 ``strategy.signal.universe_filter`` 轴取值列表。

    ``None`` 表示完整投资标的池，不应用过滤，等价于
    ``apply_universe_filter`` 原样返回预测。其他值会传给 ``backtest_runner.py``
    中的 ``apply_universe_filter``，按再平衡日期粒度执行 spec 声明的标的池限制。
    当前只支持 ``"liquid"``，用于 sp500_options 的低 half-spread 分位数子集。

    取值来自 ``setup.yaml`` 中的 ``backtest.sweep.universe_filter``，是将规范 sweep
    固定到单个投资标的池的标量。sp500_options 使用 ``"liquid"``，因为计入成本后，
    这是 HTM straddle 策略唯一具有经济意义的标的池；其他案例未设置该值，因此
    返回 ``[None]``。``"full"`` 和 ``"none"`` 会统一为 ``None``，使引入标的池轴
    之前、spec 中不含 ``signal.universe_filter`` 的 registry 行保持 hash 稳定。

    注意：``backtest.sweep.htm_cost_cascade.universes`` 是仅供第 18 章使用的独立
    配置块，由 ``14_costs.py`` 通过 ``get_htm_cost_cascade`` 直接读取。它表示
    成本比较轴（full 与 liquid），不参与规范 rank-1 sweep。
    """
    sweep = load_sweep(case_study)
    uf = sweep.get("universe_filter")
    if uf is not None:
        return [(None if str(uf).lower() in ("full", "none") else str(uf))]
    return [None]


def get_position_risk_controls(case_study: str) -> list[dict]:
    """返回第 19 章持仓级风险控制，仅适用于 engine 案例。"""
    risk = load_sweep(case_study).get("risk_controls") or {}
    return list(risk.get("position") or [])


def get_portfolio_risk_controls(case_study: str) -> list[dict]:
    """返回第 19 章组合级风险控制，适用于全部案例。"""
    risk = load_sweep(case_study).get("risk_controls") or {}
    return list(risk.get("portfolio") or [])
