"""用于 Ch16–20 参数化回测的集中式扫描配置。

Ch16–19 的扫描网格（入场方案、配置器、成本网格和风险控制）在每个案例研究的
``config/setup.yaml`` 中通过 ``backtest.sweep`` 声明。``load_sweep(case_study)`` 以及
``*_for`` / ``get_*`` 辅助函数会读取该区块，并生成分派器所需格式的配置字典。没有隐式回退：
此区块为必需项，缺失时会抛出 ``KeyError``。

用法:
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

from case_studies.utils.warning_policy import warn_the_reader

# ---------------------------------------------------------------------------
# MAE/MFE 校准风险控制（Ch19）
# ---------------------------------------------------------------------------


def calibrate_trailing_stops(
    prices: pl.DataFrame,
    horizons: list[int] | None = None,
    percentiles: tuple[float, ...] = (10, 25),
    asset_col: str = "symbol",
    time_col: str = "timestamp",
    price_col: str = "close",
) -> list[dict]:
    """根据 MAE 分位数计算案例研究专属的移动止损阈值。

    使用 ml4t-diagnostic 的 excursion 模块分析不同持有期限内价格通常回撤的幅度，再将 MAE 分位数
    转换为移动止损阈值。

    参数:
        prices: 长格式 DataFrame，至少包含 [timestamp, symbol, close]。
        horizons: 要分析的 bar 跨度。日频数据默认使用 [10, 20, 40]。
        percentiles: 用于换算止损的 MAE 分位数。默认值 (10, 25) 对应较紧和中等的阈值。
        asset_col: 资产标识列名。
        time_col: 时间戳列名。
        price_col: 收盘价列名。

    返回值:
        风险控制字典列表，结构与 setup.yaml 中已声明的 ``backtest.sweep.risk_controls.position`` 条目
        相同；名称类似 ``trailing_mae_p10_h20``（20-bar 跨度下 MAE 的第 10 分位数）。
    """
    import numpy as np
    from ml4t.diagnostic.evaluation.excursion import analyze_excursions

    if horizons is None:
        horizons = [10, 20, 40]

    # 汇总所有资产，得到资产池级的 excursion 轮廓
    # 键：(horizon, percentile) → 各资产 MAE 值列表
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

    # 根据汇总后的 MAE 分位数构建校准后的移动止损配置
    controls: list[dict] = []
    seen_thresholds: set[float] = set()

    for h in horizons:
        for p in percentiles:
            vals = mae_by_hp[(h, p)]
            if not vals:
                continue
            # 所有资产的中位数可形成稳健的资产池级阈值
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

    # 按阈值排序，使扫描顺序更易阅读
    controls.sort(key=lambda c: c["threshold"])
    return controls


# ---------------------------------------------------------------------------
# setup.yaml 驱动的扫描加载器（Ch16–19）
# ---------------------------------------------------------------------------


def load_sweep(case_study: str) -> dict:
    """返回案例研究 setup.yaml 中的 ``backtest.sweep`` 区块。

    该区块按案例研究声明 Ch16–19 的扫描网格（信号选择、配置器、成本网格和风险控制）。若区块缺失，
    则抛出 ``KeyError``，不会回退到模块级常量。配置结构示例见
    ``case_studies/us_firm_characteristics/config/setup.yaml``。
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
    # 通过 get_case_study_dir 解析，确保 setup.yaml 与模型阶段从同一位置读取：生产环境的源代码树，
    # 或设置 ML4T_OUTPUT_DIR 时的对应位置（测试以及 create_experiment 流程中，读者会在隔离的实验副本内
    # 修改 backtest.sweep/costs/execution）。
    from utils.paths import get_case_study_dir

    # create=False：读取配置绝不能创建案例研究目录。在 ML4T_OUTPUT_DIR 下意外执行 mkdir，
    # 会让 create_experiment 误以为实验已经存在。
    return get_case_study_dir(case_study, create=False) / "config" / "setup.yaml"


def _load_setup(case_study: str) -> dict:
    return yaml.safe_load(_setup_path(case_study).read_text())


def get_declared_long_short(case_study: str) -> bool:
    """判断案例研究声明的选取模式是否为横截面多空。

    委托给 ``get_backtest_config``，由该函数从 ``mapping.position_state_space`` 读取。这里表示的是
    选取模式，而非 ``account.allow_short_selling``：账户标志代表执行权限，两者可能不同。
    ``sp500_options`` 因卖出跨式期权而启用该权限，但它的状态空间是 ``short_straddle_hedged``，
    属于单边做空，不会构建横截面空头腿，因此其回测相应设置 ``long_short: False``。若按账户权限
    标志设定集中度网格，就会将运行时并未缩小的上限减半。
    """
    from case_studies.utils.backtest_loaders import get_backtest_config

    return bool(get_backtest_config(case_study).long_short)


def get_execution_defaults(case_study: str) -> dict:
    """返回 setup.yaml 中的 ``execution:`` 区块。

    引擎级默认值的唯一来源，包括 ``initial_cash``、``share_type`` 和 ``allocator_lookback``。缺失时抛出
    ``KeyError``；Ch16–19 笔记本不得自行声明 INITIAL_CASH 常量。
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
    """返回基于矩估计的配置器所用案例级回看长度（标的价格 bar 数）。

    从 ``setup.yaml::execution.allocator_lookback`` 读取，并统一应用于 inverse_vol、risk_parity、hrp、
    mvo_ledoit_wolf，使配置器按方法而非窗口长度进行比较。bar 数按配置器读取的价格 DataFrame 计算；
    即使按月再平衡，频率通常仍为日频。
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
    "signal": 0,  # 0 = 全部预测（等权基准）
    "allocation": 10,  # 基准 Sharpe 最高的 top-10 个模型配置
    "cost_sensitivity": 1,  # 每个 label 的 {signal+allocation} 中 top-1
    "risk_overlay": 1,  # 每个 label 的 {signal+allocation} 中 top-1
}

_DEFAULT_CHECKPOINTS_PER_CONFIG = 1


def get_top_n_predictions(case_study: str, stage: str) -> int:
    """返回从上游阶段传入 ``stage`` 的 top-N 个预测。

    从 ``backtest.sweep.top_n_predictions[stage]`` 读取，并采用安全的回退规则。``stage`` 只能是
    ``signal | allocation | cost_sensitivity | risk_overlay`` 之一。未知阶段名称会抛出 ``ValueError``，
    而不是 ``KeyError``，使堆栈信息能明确区分阶段拼写错误与 YAML 缺键。

    对于 ``allocation``，计数单位是*模型配置*——一个 ``(family,
    config_name)`` 组合——而不是单条预测。每个推进到下游的配置会贡献多少个检查点，见
    ``get_checkpoints_per_config``。
    """
    if stage not in _STAGE_DEFAULTS:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(_STAGE_DEFAULTS)}")
    block = load_sweep(case_study).get("top_n_predictions") or {}
    return int(block.get(stage, _STAGE_DEFAULTS[stage]))


def top_n_cap(top_n: int) -> int | None:
    """返回 ``top_n`` 指定的上限；若其表示全部候选项，则返回 ``None``。

    ``top_n_predictions`` 使用 ``0`` 表示“全部”。``_STAGE_DEFAULTS["signal"]`` 也为 0；所有随包发布
    的 ``setup.yaml`` 都在 "all signal predictions" 注释下声明 ``signal: 0``。四个信号阶段笔记本
    都按此解释，并通过 ``if TOP_N_PREDICTIONS > 0`` 决定是否截断。

    allocation 阶段此前没有这一解释，因此同一个数值到了下一阶段含义相反：``0`` 会传入 SQL
    ``LIMIT 0`` 和 ``.head(0)``，结果为空。从此处统一读取上限，确保各阶段对同一数值含义一致。
    负值属于调用方错误，不是“全部”的另一种写法；SQLite 的 ``LIMIT -1`` 表示不限制，宽度计算中的
    负值若未经处理，还可能按“一”继续传递。
    """
    width = int(top_n)
    if width < 0:
        raise ValueError(f"top_n must be 0 (every candidate) or positive, got {top_n!r}")
    return width or None


def get_checkpoints_per_config(case_study: str) -> int:
    """返回每个进入下游的模型配置会贡献多少个检查点。

    从 ``backtest.sweep.checkpoints_per_config`` 读取。默认值为 1，表示配置以其单个最佳检查点进入资
    产配置扫描，避免同一模型大量检查点挤占其他模型家族的名额。
    """
    value = load_sweep(case_study).get("checkpoints_per_config")
    if value is None:
        return _DEFAULT_CHECKPOINTS_PER_CONFIG
    return int(value)


def get_expensive_allocators_skip(case_study: str) -> bool:
    """返回 Ch17 是否应跳过 MVO/HRP（为日内案例提供的特殊处理开关）。"""
    return bool(load_sweep(case_study).get("expensive_allocators_skip", False))


def get_cost_grid_half_spread_usd(case_study: str) -> list[float]:
    """返回按股成本情景扫描所用的半点差网格（美元/股）。

    Ch18 成本敏感性分析会对声明成本模型为 ``per_share_plus_spread`` 的案例研究使用此网格
    （etfs、nasdaq100_microstructure）。键缺失时返回空列表；此时该案例研究只使用 bps 成本网格。
    """
    block = load_sweep(case_study).get("cost_grid_half_spread_usd")
    if block is None:
        return []
    return [float(v) for v in block]


def get_per_share_commission(case_study: str, default: float = 0.0035) -> float:
    """返回 ``costs.per_share`` 中的按股佣金（美元/股）。

    这是 Ch18 按股成本配套方案的唯一来源。主要成本模型采用 bps 的案例研究（例如
    sp500_equity_option_analytics）可能没有 ``costs.per_share`` 键；此时返回 ``default``，即 IBKR
    Pro Tiered 顶层费率 $0.0035/股。此函数替代成本笔记本中临时读取
    ``open(setup.yaml)["costs"]["per_share"]`` 的做法。
    """
    costs = _load_setup(case_study).get("costs") or {}
    return float(costs.get("per_share", default))


def get_cadence_sweep(case_study: str) -> list[str]:
    """返回 Ch18 频率 × 成本热力图使用的备选再平衡频率列表。

    从 setup.yaml 的 ``backtest.sweep.cadence_sweep`` 读取。供分析再平衡频率敏感性的案例研究使用
    （nasdaq100_microstructure）。键缺失时返回空列表，表示该案例研究不扫描频率。这些取值属于引擎
    的频率词汇，例如 ``15_minute``、``1_hour``。
    """
    block = load_sweep(case_study).get("cadence_sweep")
    if block is None:
        return []
    return [str(c) for c in block]


# --- 按日历解析配置器回看窗口 -----------------------------------------------

# setup.yaml 配置器条目中可识别的日历标记。数值乘数从标记前缀读取（例如 ``3M`` → 3 × month）。
_CALENDAR_UNITS_PER_YEAR = {
    "Y": 1,
    "M": 12,
    "W": 52,
    "D": None,  # 对 D 特殊处理，直接使用 periods_per_year（适用于日内频率）
}


def _resolve_calendar_lookback(value, periods_per_year: float) -> int:
    """将 ``"3M"`` / ``"6M"`` / ``"1Y"`` 标记转换为标的价格 bar 数。

    ``periods_per_year`` 表示每年的**价格数据 bar 数**，而不是 Sharpe 年化系数；对于大多数案例研究，
    标的价格为日频时二者都为 252，因而数值相同。配置器读取原始 ``prices`` DataFrame，其行频率是
    价格数据频率，而非再平衡频率；滚动波动率窗口也按这些行计数。

    二者定义不一致的情形：
      - crypto_perps_funding：``evaluation.periods_per_year=365`` 是日频等价年化系数，但底层数据为
        8 小时频率（每年 1095 根 bar）。未来可通过每个案例研究的 ``evaluation.bars_per_year`` 字段覆盖；
        在该字段加入之前，非日频底层数据的案例研究应在 setup.yaml 中直接声明 bar 数。
      - nasdaq100_microstructure：同样是年化频率与底层数据频率不一致（底层数据为日内频率）。

    整数值保持不变并直接传递（兼容旧版 ``vol_window: 63``）。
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
        # D → 直接使用 periods_per_year（假定 ppy 按日频 bar 计数；
        # 底层数据为日内频率、但仍按日度 MTM 评估的案例研究继续使用 ppy=252）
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


# 宽度解析器在作出判断前读取多少个已注册预测集合。
# 集合宽度一致时，一个就足够；不一致时，一个也无法发现。
_RANKED_WIDTH_SAMPLE = 8


def ranked_cross_section_width(
    case_study: str, label: str, *, split: str = "validation"
) -> int | None:
    """返回入场方案扫描要排名的预测集合中的不同标的数。

    以下情形返回 ``None``：对于 ``(label, split)`` 尚无注册记录、已注册集合对应的产物缺失，
    或抽样集合的宽度不一致。
    模型阶段尚未运行的案例研究还没有可排名的横截面；若此时虚构一个值，就会拒绝一个本身配置正确的扫描。

    此处从注册表抽样，而不是查询调用方正在扫描的实际资产集合；二者并非同一问题。例如，
    `cme_futures/13_backtest` 会选择正式或预览候选项，若从不相关集合读取宽度，就可能排除对实际扫描
    集合可行的集中度值。因此，只有在样本结果完全一致时，解析器才返回宽度——最多八组已注册集合
    均报告相同宽度；否则返回 ``None``，保留调用方自己的值。若调用方知道实际范围，可传入
    ``ranked_width`` 并完全跳过此解析器。

    一致性是常见情况，而非仅仅期望：2026-09-07 对 etfs、us_firm_characteristics、
    sp500_equity_option_analytics 和 us_equities_panel 中每个标签的六组注册集合进行测量，每个标签
    都只有一个宽度，分别为 99、3,708、549 和 3,147。

    这里统计窗口内不同标的数，与调用方从价格面板取得的数量相同，因此 ``get_entry_schemes_for`` 比较
    的是同类指标。实际限制排名范围的是逐日期横截面，其数量更少：etfs 为 88，对比总计 99；
    us_firm_characteristics 为 2,032，对比总计 3,708。若改用该数值，会改变当前可行的集中度；那是
    规则本身的另一项决策。本函数只负责确定规则读取哪一组数据。
    """
    import sqlite3

    from case_studies.utils.registry.store import _case_dir, _registry_db_path, _run_log_dir

    case_dir = _case_dir(case_study)
    db_path = _registry_db_path(case_dir)
    if not db_path.is_file():
        return None
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
            rows = db.execute(
                """
                SELECT p.prediction_hash
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE t.label = ? AND p.split = ?
                LIMIT ?
                """,
                (label, split, _RANKED_WIDTH_SAMPLE),
            ).fetchall()
    except sqlite3.Error:
        return None

    widths: set[int] = set()
    for (prediction_hash,) in rows:
        artifact = _run_log_dir(case_dir) / "predictions" / prediction_hash / "predictions.parquet"
        if not artifact.is_file():
            continue
        try:
            widths.add(
                int(pl.scan_parquet(artifact).select(pl.col("symbol").n_unique()).collect().item())
            )
        except (pl.exceptions.PolarsError, OSError, ValueError):
            return None
    if not widths:
        return None
    if len(widths) > 1:
        warn_the_reader(
            f"{case_study}/{label}: registered prediction sets disagree on the ranked "
            f"cross-section ({sorted(widths)}), so the entry-scheme feasibility rule falls "
            "back to the caller's price-panel width. Pass ranked_width= with the width of "
            "the population actually being swept.",
            source="ranked_width_from_registry",
            key=(case_study, label, tuple(sorted(widths))),
        )
        return None
    return widths.pop()


def get_entry_schemes_for(
    case_study: str,
    label: str,
    n_assets: int,
    long_short: bool,
    *,
    ranked_width: int | None = None,
) -> list[dict]:
    """从 setup.yaml 为 ``(case_study, label)`` 生成 Ch16 入场方案。

    读取按标签配置的 ``backtest.sweep.{top_k_grid, percentile_grid, quantile_grid}``，为每个
    (axis × value) 组合生成一个方案字典，并根据 ``n_assets`` 筛选可行项。输出字典符合
    Ch16 回测笔记本使用的结构（每个 (axis, value) 一项）。

    分位数方案（``quintile_long_short`` / ``decile_long_short``）无论 ``long_short`` 参数如何，都会
    设置 ``long_short=True``，因为其定义本身就是多空。``long_short`` 仅控制 top-k / percentile
    方案的方向。

    若案例研究声明了 ``backtest.sweep.signal_nasdaq100`` 区块（nasdaq100 v4 槽位机制扫描），则将
    该区块生成的方案追加进来。笛卡尔组合规则见 ``get_signal_nasdaq100_schemes_for``。

    ``n_assets`` 是价格面板宽度，而排名选择的边界由预测横截面决定；二者数值可能不同。每个调用方
    都根据已加载面板得到 ``n_assets``，但排名范围由拟合阶段实际评分的预测决定。``ranked_width``
    表示后者；调用方未提供时会从注册表解析。下方的可行性规则按二者中较窄的范围执行。

    当前在 `main` 分支上二者一致，因此问题尚未出现，也无法触发原本要捕获的条件。若以后拟合阶段
    缩小范围但面板不变（例如增加预览层级、按笔记本设置 ``max_symbols``，或某家族只对部分标的评分），
    就会重现故障：十二次回测有 Sharpe 却没有交易，四个笔记本在下游若干阶段失败。
    """
    sweep = load_sweep(case_study)
    schemes: list[dict] = []
    if ranked_width is None:
        ranked_width = ranked_cross_section_width(case_study, label)
    tradeable = n_assets if ranked_width is None else min(n_assets, ranked_width)

    top_k_by_label = sweep.get("top_k_grid") or {}
    pct_by_label = sweep.get("percentile_grid") or {}
    qnt_by_label = sweep.get("quantile_grid") or {}

    # 严格标签门禁。若 YAML 声明了三个网格中的任意一个，
    # 但标签未出现在其中任何网格里，就抛出异常——静默返回空方案列表，会让拼写错误的 LABEL papermill
    # 参数在没有警告的情况下注册零次回测（Ch16/13 对方案的循环没有
    # else-clause）。保留“完全没有 backtest.sweep 区块”的旧路径：
    # 三个网格都为空或缺失时，继续执行并返回 []
    # （明确选择旧版 ``get_entry_schemes(...)`` 辅助函数的调用方
    # 仍可正常使用）。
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

    declared_top_k = [int(k) for k in top_k_by_label.get(label, [])]
    top_k_schemes: list[dict] = []
    for k in declared_top_k:
        # k == tradeable 表示持有整个横截面，即等权基准，而非基于预测的组合；
        # 将其排除，以与 get_top_k_values_for 保持一致。
        if k >= tradeable:
            continue
        # 多头与空头的选取必须互不重叠。保留声明的网格，
        # 只排除可用横截面无法实现的成员。
        if long_short and 2 * k > tradeable:
            continue
        top_k_schemes.append(
            {
                "name": f"ew_top{k}",
                "method": "equal_weight_top_k",
                "top_k": k,
                "long_short": long_short,
            }
        )
    # 在此处抛出异常，而不是交给调用方的空列表保护，因为只有当前作用域同时持有这两个数值。
    # 若调用方再报告 `n_assets`，报告的正是检查未使用的数值；原始故障就是这样表现出来的。
    # 面板过窄的情形（`tradeable == n_assets`）仍交给该保护处理，因为它会指出正确的数值。
    if declared_top_k and not top_k_schemes and tradeable < n_assets:
        raise ValueError(
            f"no concentration declared for {case_study}/{label} can be realized: "
            f"backtest.sweep.top_k_grid declares {sorted(declared_top_k)}, and the "
            f"predictions this sweep ranks carry {tradeable} symbols against a price "
            f"panel of {n_assets}. Every k is at or above the ranked cross-section, so "
            "each would hold all of it rather than select from it, and every backtest "
            "in the sweep would record num_trades = 0 while still reporting a Sharpe. "
            "Narrow the price panel and the fitting stages together, or declare a "
            "smaller concentration."
        )
    schemes.extend(top_k_schemes)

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

    # nasdaq100 v4 槽位机制——区块存在时追加。
    if "signal_nasdaq100" in sweep:
        schemes.extend(get_signal_nasdaq100_schemes_for(case_study, label, n_assets))

    return schemes


def get_signal_nasdaq100_schemes_for(
    case_study: str,
    label: str,
    n_assets: int,
) -> list[dict]:
    """将 ``backtest.sweep.signal_nasdaq100`` 区块展开为入场方案。

    区块结构（除特别注明外，所有键均为必填）：:

        signal_nasdaq100:
          selection_method: [slot_persistent_signal_exit, eq_w_topk]
          long_q: [0.90, 0.95, 0.99]      # slot only — entry quantile
          direction: [long_only, long_short]
          max_slots: [5, 10, 20]           # slot only — concurrent holdings
          hold_bars: [8, 16, 32]           # slot only — max-hold backstop
          exit_signal_q: [null, 0.30, ...] # slot only — stay threshold, null disables
          pred_freshness_max_min: 14       # slot only — backward-asof tolerance
          bars_per_day_grid: [14]          # slot only — execution cadence
          top_k_grid: [5, 10, 20]          # eq_w_topk only — top-k holdings
          lookback_days: 21                # slot only — rolling window depth

    槽位机制只支持单一方向（槽位账簿不能同时持有多头和空头）；因此会丢弃 slot × long_short 组合。
    eq_w_topk 则通过规范的 long_short 维度支持两个方向。

    每个方案的 ``name`` 根据笛卡尔组合坐标生成，以便区分注册表记录。``selection_method_config``
    中的键会被平铺到方案字典中，现有的 14_backtest.py 循环可将其原样传给 ``run_backtest``。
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
    # 接受标量或 `null` 类型的 exit_signal_q（例如 ``exit_signal_q: null``），
    # 避免在远离配置的位置抛出含义不明的 ``list(None)`` TypeError。
    raw_exit = block.get("exit_signal_q", [None])
    exit_qs = list(raw_exit) if isinstance(raw_exit, list) else [raw_exit]
    pred_freshness = block.get("pred_freshness_max_min")
    bpd_grid = [int(v) for v in block.get("bars_per_day_grid", [])]
    top_k_grid = [int(v) for v in block.get("top_k_grid", [])]
    lookback_days = int(block.get("lookback_days", 21))

    # 对未知方向、缺失的必填键或拼写错误直接抛出异常：否则 YAML 拼写错误（例如 ``max_slot:`` 或
    # ``bars_per_day:``）会让对应网格为空，静默地将笛卡尔积缩减为零个方案，
    # 并注册零次回测——这正是严格标签门禁要防止的故障模式。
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
            long_q=long_qs,
            max_slots=max_slots_grid,
            hold_bars=hold_bars_grid,
            bars_per_day_grid=bpd_grid,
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
                    # 槽位账簿按构造只能采用单一方向：
                    # 支持 long_only/short_only，丢弃 long_short。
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
                    # 与 `get_top_k_values_for` 使用相同的上限，这里也必须应用：此分支根据自身的
                    # `direction` 轴设置 `long_short`，因此 `(n_assets // 2, n_assets)` 中的 `k`
                    # 会以 `ewtopk_ls_k<k>` 注册，却按截断后的一半运行。`direction` 属于单个方案，
                    # 因此应使用它，而非案例研究的声明模式。
                    if top_k >= n_assets or (ls and 2 * top_k > n_assets):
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
        # 请求的方法展开后若得到零个方案，就会造成验证要捕捉的静默零结果
        # （例如仅含槽位的区块将 direction=[long_short] 作为方向，随后被槽位逻辑丢弃；
        # 或所有网格值都因 max_slots/top_k >= n_assets 而被筛掉）。应直接抛出异常。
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
    *,
    long_short: bool | None = None,
    ranked_width: int | None = None,
) -> list[int]:
    """返回 Ch17 使用的 ``(case_study, label)`` Top-K 网格。

     排除 k >= n_assets 的值（持有全部资产等同于等权基准，不是基于预测的组合）。若未声明
     ``backtest.sweep.top_k_grid[label]``，则抛出 ``KeyError``；筛选后网格为空时抛出 ``ValueError``。

     多空策略在多头和空头各选 ``k`` 个标的，因此上限为资产池的一半，而不是整个资产池。``long_short``
     启用时，``signals.py`` 会将 ``eff_k`` 限制到 ``n_assets // 2``；同时 ``top_k`` 会通过
     ``plan_backtests(signal=...)`` 纳入运行身份。因此，落在半开区间 ``(n_assets // 2, n_assets)`` 的
     ``k`` 会通过本筛选、按声明的 ``k`` 注册，却会按截断值运行。两个此类值会注册为不同身份，却产
     生逐字节相同的权重序列。``get_entry_schemes_for`` 因接受 ``long_short`` 参数，已排除这一区间；
     本函数是同一网格的另一半，必须采用相同规则。

     ``long_short`` 默认使用案例研究声明的选取模式，即 ``get_backtest_config`` 读取的同一个
     ``mapping.position_state_space``。现有调用方也都将其作为 ``bt_config.long_short`` 传给
     ``get_entry_schemes_for``。不能改用 ``account.allow_short_selling``：那是执行权限；
     ``sp500_options`` 虽启用了该权限，实际选取模式仍为仅做多。若需覆盖，显式传入 long_short。

     空网格绝不是合法结果：调用方会将其乘入扫描规模，因此零个集中度参数会产生零次回测，扫描循环
     仍会结束并报告完成，却没有注册任何记录。只有下游风险覆盖笔记本会发现问题，并误认为操作员
     漏跑了本阶段。应在此处抛出异常，因为此时仍能看到真正原因——资产池上限小于最小声明 k。

     ``ranked_width`` 表示预测横截面；未提供时从注册表解析。按 ``get_entry_schemes_for`` 中相同的
     原因，筛选采用 ranked_width 与 ``n_assets`` 中较小者。这两个函数共同定义同一网格，必须
     使用相同筛选规则，否则扫描流程和配套测试会对哪些集中度可行得出不同结论。
    """
    sweep = load_sweep(case_study)
    grid = (sweep.get("top_k_grid") or {}).get(label)
    if grid is None:
        raise KeyError(
            f"backtest.sweep.top_k_grid[{label!r}] not declared in "
            f"case_studies/{case_study}/config/setup.yaml"
        )
    if long_short is None:
        long_short = get_declared_long_short(case_study)
    if ranked_width is None:
        ranked_width = ranked_cross_section_width(case_study, label)
    tradeable = n_assets if ranked_width is None else min(n_assets, ranked_width)
    ceiling = tradeable // 2 if long_short else tradeable
    values = [
        int(k) for k in grid if int(k) < tradeable and not (long_short and 2 * int(k) > tradeable)
    ]
    if not values:
        smallest = min(int(k) for k in grid)
        # 资产池必须容纳的数量，两种情形并不相同。多空策略的两侧各选 `k` 个标的，因此需要 `2k`；
        # 此时提示 "raise MAX_SYMBOLS above k" 会让读者去调一个无法解决问题的上限，
        # 更糟时，测试夹具根本无法达到该上限。
        needed = (
            f"at least {2 * smallest} names for the smallest declared k of {smallest} "
            f"({smallest} long and {smallest} short)"
            if long_short
            else f"more than {smallest} names for the smallest declared k"
        )
        side = f"long-short ceiling ({ceiling})" if long_short else "universe"
        raise ValueError(
            f"top_k_grid[{label!r}] = {list(grid)} is empty after filtering against "
            f"{tradeable} tradeable names for case_studies/{case_study} (price panel "
            f"{n_assets}, ranked cross-section {ranked_width}): every declared k holds "
            f"the whole {side}. A cross-sectional sweep here needs {needed}. Raise the "
            f"universe cap (MAX_SYMBOLS) if the panel has them, widen the panel if it "
            f"does not, or declare a smaller k."
        )
    return values


_MOMENT_ALLOCATORS = {"inverse_vol", "risk_parity", "hrp", "mvo_ledoit_wolf", "mvo"}
_LOOKBACK_KEYS = ("vol_window", "lookback")


def get_allocators(case_study: str) -> list[dict]:
    """返回 Ch17 的配置器配置（从 setup.yaml 注入回看窗口）。

    每个字典都符合 ``case_studies.utils.backtest_runner._apply_allocation`` 使用的结构：
    ``{"method": str, ...kwargs}``。常见参数包括 ``vol_window``、``lookback``、``max_weight``。

    基于矩的配置器（inverse_vol、risk_parity、hrp、mvo_ledoit_wolf）从案例级
    ``execution.allocator_lookback`` 接收 ``vol_window`` / ``lookback``；统一窗口使配置器之间
    可比较。仍支持在单个条目上使用日历字符串回退值（``"3M"`` / ``"6M"``）进行覆盖，但标准路径
    使用案例级回看窗口。

    setup.yaml 中的 ``name`` 键仅是便于阅读的元数据；此处会将其移除，使分派器接收稳定的配置结构，
    并确保资产配置阶段的注册表哈希可复现。
    """
    raw = load_sweep(case_study).get("allocators") or []
    cs_lookback = None
    if any(a.get("method") in _MOMENT_ALLOCATORS for a in raw):
        cs_lookback = get_allocator_lookback(case_study)
    ppy = _periods_per_year_for(case_study) if _needs_calendar_resolve(raw) else None
    resolved = []
    for entry in raw:
        out = {k: v for k, v in entry.items() if k != "name"}
        # 为未显式覆盖单条配置的基于矩估计的配置器注入案例级回看窗口。
        if out.get("method") in _MOMENT_ALLOCATORS and cs_lookback is not None:
            if out["method"] in {"mvo", "mvo_ledoit_wolf"}:
                out.setdefault("lookback", cs_lookback)
            else:
                out.setdefault("vol_window", cs_lookback)
        # 根据 ppy 解析日历字符串覆盖值（如 ``"3M"`` 等）。
        for key in _LOOKBACK_KEYS:
            if key in out and isinstance(out[key], str):
                if ppy is None:
                    raise RuntimeError("calendar lookback resolution requires periods_per_year")
                out[key] = _resolve_calendar_lookback(out[key], ppy)
        resolved.append(out)
    return resolved


def _needs_calendar_resolve(allocators: list[dict]) -> bool:
    return any(isinstance(a.get(k), str) for a in allocators for k in _LOOKBACK_KEYS)


def get_allocator_label(alloc: dict) -> str:
    """返回配置器字典的可读名称（``alloc['method']``）。"""
    return str(alloc.get("method", "unknown"))


def get_cost_grid_bps(case_study: str) -> list[float]:
    """返回 Ch18 成本扫描网格，单位为 bps（合并佣金和滑点）。"""
    return [float(c) for c in (load_sweep(case_study).get("cost_grid_bps") or [])]


def get_htm_cost_cascade(case_study: str) -> dict:
    """返回 Ch18 的 HTM 成本级联区块（仅用于 sp500_options）。

    该级联用于执行 O'Donovan & Yu (2025) 持有至到期的成本分析：只计算入场时半点差所占比例，并可
    选限制到流动性较好的资产池子集（第 3 级）。区块缺失时抛出 ``KeyError``；采用标准 bps 成本
    模式的案例研究应改用 :func:`get_cost_grid_bps`。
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
    """返回 ``strategy.signal.universe_filter`` 轴需要扫描的取值列表。

    ``None`` 表示完整资产池（不应用过滤，相当于 ``apply_universe_filter`` 原样返回预测）。其他取值会
    传给 ``backtest_runner.py`` 中的 ``apply_universe_filter``，按再平衡日期粒度实施配置规格声明的资
    产池限制。该函数支持两个名称：``"liquid"``（sp500_options 半点差处于较低分位数的资产子集）和
    ``"cost_feasible"``（nasdaq100_microstructure 按拆分冻结的标的列表，位于
    ``setup.yaml::universe.cost_feasible``）；其他取值会抛出异常。

    值来自 ``setup.yaml`` 的 ``backtest.sweep.universe_filter``：单个标量值，用于将规范扫描固定到一个
    资产池。sp500_options 使用 ``"liquid"``（考虑成本后，HTM 跨式期权策略唯一具备经济可行性的资
    产池）；其他案例均未设置，因此返回 ``[None]``。``"full"`` 和 ``"none"`` 会规范化为 ``None``，
    使资产池轴引入之前注册的记录（配置规格中不含 ``signal.universe_filter``）继续保持哈希稳定。

    注意：``backtest.sweep.htm_cost_cascade.universes`` 是单独的、仅供 Ch18 使用的区块，由
    ``15_costs.py`` 通过 ``get_htm_cost_cascade`` 直接读取；它提供成本比较轴（完整池与流动性池），
    不参与规范 rank-1 扫描。
    """
    sweep = load_sweep(case_study)
    uf = sweep.get("universe_filter")
    if uf is not None:
        return [(None if str(uf).lower() in ("full", "none") else str(uf))]
    return [None]


def get_position_risk_controls(case_study: str) -> list[dict]:
    """返回 Ch19 的仓位级风险控制（仅适用于使用引擎的案例研究）。"""
    risk = load_sweep(case_study).get("risk_controls") or {}
    return list(risk.get("position") or [])


def get_portfolio_risk_controls(case_study: str) -> list[dict]:
    """返回 Ch19 的投资组合级风险控制（适用于所有案例研究）。"""
    risk = load_sweep(case_study).get("risk_controls") or {}
    return list(risk.get("portfolio") or [])


def get_signal_passes_for(case_study: str) -> dict | None:
    """返回信号阶段声明的两阶段计划；若未声明则返回 ``None``。

    结构来自 ``setup.yaml`` 中的 ``backtest.sweep.signal_passes``::

        signal_passes:
          baseline_schemes: [ew_top5, ew_top10, ew_top20]
          baseline_universe: cost_feasible
          mechanism_top_n: 8
          reference_schemes: [ew_top5, ew_top10, ew_top20]
          reference_universe: full

    第 1 阶段在 ``baseline_universe`` 上，对所有符合条件的预测运行 ``baseline_schemes``。第 2 阶段对
    ``baseline_universe`` 运行其余所有入场方案，并对 ``reference_universe`` 运行
    ``reference_schemes``；输入为 pass-1 Sharpe 最高的 ``mechanism_top_n`` 个预测。

    未声明该区块的案例研究返回 ``None``，其扫描仍是覆盖完整笛卡尔积的单阶段流程；除
    ``nasdaq100_microstructure`` 外，其余案例研究均如此运行。

    资产池名称会按 ``get_universe_filters_for`` 的规则规范化：``full`` 和 ``none`` 都转为
    ``None``。因为将 ``None`` 写入配置规格与完全不含该键并不相同，而资产池轴引入前注册的每行都不
    含该键。

    区块已声明但不可用时会抛出异常，而不是返回一个静默扫描零项的计划：若 ``baseline_schemes``
    为空，第 1 阶段就会遍历零条方案、无法排名，并将空选择交给第 2 阶段；扫描仍会报告完成，却不会
    注册任何结果。
    """
    sweep = load_sweep(case_study)
    block = sweep.get("signal_passes")
    if block is None:
        return None

    def _universe(key: str) -> str | None:
        raw = block.get(key)
        if raw is None:
            return None
        return None if str(raw).lower() in ("full", "none") else str(raw)

    baseline = [str(x) for x in (block.get("baseline_schemes") or [])]
    reference = [str(x) for x in (block.get("reference_schemes") or [])]
    top_n = int(block.get("mechanism_top_n") or 0)
    if not baseline or top_n <= 0:
        msg = (
            f"backtest.sweep.signal_passes for {case_study} declares "
            f"baseline_schemes={baseline} and mechanism_top_n={top_n}; both must be "
            "non-empty or the sweep ranks nothing and pass 2 selects nothing. Remove "
            "the block to sweep the full cross-product instead."
        )
        raise ValueError(msg)
    return {
        "baseline_schemes": baseline,
        "baseline_universe": _universe("baseline_universe"),
        "mechanism_top_n": top_n,
        "reference_schemes": reference,
        "reference_universe": _universe("reference_universe"),
    }
