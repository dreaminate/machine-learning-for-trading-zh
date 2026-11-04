from __future__ import annotations

from datetime import datetime

import polars as pl

from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices
from case_studies.utils.backtest_presets import (
    SP500_OPTIONS_SCHEDULE_CONTRACT,
    cost_view,
    ensure_backtest_spec,
    is_backtest_spec,
    load_backtest_preset,
    strategy_view,
)
from case_studies.utils.backtest_runner import normalize_prediction_columns
from case_studies.utils.registry.specs import backtest_hash_from_parts
from case_studies.utils.registry.store import _infer_stage


def test_etf_backtest_base_preset_exists() -> None:
    preset = load_backtest_preset("etfs")
    assert preset["calendar"]["calendar"] == "NYSE"
    assert preset["commission"]["rate"] == 0.0006
    assert preset["slippage"]["rate"] == 0.0004


def test_ensure_backtest_spec_builds_composite_spec() -> None:
    bt = get_backtest_config("etfs")
    prices = load_backtest_prices("etfs", max_symbols=2)
    legacy_spec = {
        "chapter": "ch18",
        "signal": {"method": "equal_weight_top_k", "top_k": 10, "long_short": False},
        "execution": {
            "mode": "engine",
            "engine_preset": "realistic",
            "cadence": bt.cadence,
            "fill_timing": bt.execution_delay.upper(),
        },
        "costs": {"commission_bps": 6.0, "slippage_bps": 4.0},
        "allocation": {"method": "risk_parity", "top_k": 10},
    }
    spec = ensure_backtest_spec(
        "etfs",
        bt,
        legacy_spec,
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )

    assert is_backtest_spec(spec)
    assert spec["strategy"]["signal"]["method"] == "equal_weight_top_k"
    assert spec["strategy"]["allocation"]["method"] == "risk_parity"
    assert spec["strategy"]["rebalance"]["cadence"] == bt.cadence
    assert spec["backtest_config"]["commission"]["rate"] == 0.0006
    assert spec["backtest_config"]["slippage"]["rate"] == 0.0004
    assert spec["backtest_config"]["metadata"]["prediction_hash"] == "pred123"
    assert cost_view(spec) == {"commission_bps": 6.0, "slippage_bps": 4.0}


def test_backtest_hash_changes_with_resolved_config() -> None:
    bt = get_backtest_config("etfs")
    prices = load_backtest_prices("etfs", max_symbols=2)
    base = {
        "signal": {"method": "equal_weight_top_k", "top_k": 10, "long_short": False},
        "execution": {
            "mode": "engine",
            "engine_preset": "realistic",
            "cadence": bt.cadence,
            "fill_timing": bt.execution_delay.upper(),
        },
        "costs": {"commission_bps": 6.0, "slippage_bps": 4.0},
    }
    cheap = ensure_backtest_spec(
        "etfs",
        bt,
        base,
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )
    expensive = ensure_backtest_spec(
        "etfs",
        bt,
        {**base, "costs": {"commission_bps": 10.0, "slippage_bps": 4.0}},
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )

    assert backtest_hash_from_parts("pred123", cheap) != backtest_hash_from_parts(
        "pred123", expensive
    )


def test_stage_inference_supports_v2_specs() -> None:
    spec = {
        "version": 2,
        "chapter": "ch19",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 10},
            "rebalance": {"mode": "engine", "cadence": "monthly_month_end"},
            "risk": {"name": "trailing", "position_rules": [{"type": "trailing_stop"}]},
        },
        "backtest_config": {"commission": {"rate": 0.0006}, "slippage": {"rate": 0.0004}},
    }
    assert _infer_stage(spec) == "risk_overlay"
    assert strategy_view(spec)["risk"]["name"] == "trailing"


def test_microstructure_preset_auto_loads_quote_columns() -> None:
    prices = load_backtest_prices("nasdaq100_microstructure", max_symbols=2)

    assert "bid_open" in prices.columns
    assert "ask_open" in prices.columns


def test_sp500_options_short_only_engine_spec_preserves_explicit_feed() -> None:
    bt = get_backtest_config("sp500_options")
    prices = load_backtest_prices("sp500_options", max_symbols=2)
    legacy_spec = {
        "chapter": "ch16",
        "signal": {
            "method": "score_weighted_top_k",
            "top_k": 10,
            "long_short": False,
            "direction": "short_only",
        },
        "execution": {
            "mode": "engine",
            "engine_preset": "realistic",
            "cadence": bt.cadence,
            "fill_timing": bt.execution_delay.upper(),
        },
        "costs": {"commission_bps": bt.commission_bps, "slippage_bps": bt.slippage_bps},
    }
    spec = ensure_backtest_spec(
        "sp500_options",
        bt,
        legacy_spec,
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
    )

    cfg = spec["backtest_config"]
    assert spec["strategy"]["rebalance"]["mode"] == "engine"
    assert spec["strategy"]["signal"]["schedule_contract"] == SP500_OPTIONS_SCHEDULE_CONTRACT
    assert cfg["account"]["allow_short_selling"] is True
    assert cfg["execution"]["execution_price"] == "quote_side"
    assert cfg["execution"]["mark_price"] == "price"
    assert cfg["feed"]["price_col"] == "instr_mid"
    assert cfg["feed"]["bid_col"] == "instr_bid"
    assert cfg["feed"]["ask_col"] == "instr_ask"


def test_ensure_backtest_spec_pins_enforce_sessions_for_cme_calendar() -> None:
    """使用 CME 日历的规格必须在构建时设置 enforce_sessions=True。

    回归情况：没有这项设置时，ensure_backtest_spec 会生成 enforce_sessions=False 的运行配置，
    但 _run_engine 随后会将其改为 True，导致计划阶段与引擎运行后的哈希不一致（verify 会触发
    "0/N in_registry"）。BacktestConfig.to_dict() 不会序列化 enforce_sessions；哈希会通过规格中的
    ``_runtime_backtest_config`` 获取它（canonical_json 对 dataclass 表示使用 default=str），
    因此运行配置是关键依据，也是本测试固定的对象。

    本测试还固定了 NYSE 投影分支不会触发重新序列化路径；其原始 ``backtest_config`` 字典和 metadata 会保留。
    """
    bt_cme = get_backtest_config("cme_futures")
    prices_cme = load_backtest_prices("cme_futures", max_symbols=2)

    canonical_cme = {
        "version": 2,
        "chapter": "ch18",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5, "long_short": True},
            "rebalance": {"mode": "engine", "cadence": bt_cme.cadence},
        },
        "backtest_config": {
            "commission": {"rate": 0.0},
            "slippage": {"rate": 0.0},
            "metadata": {"chapter": "ch18", "extra": "preserved"},
        },
    }
    spec_cme = ensure_backtest_spec(
        "cme_futures",
        bt_cme,
        canonical_cme,
        prices=prices_cme,
        prediction_hash="pred_cme",
        initial_cash=1_000_000.0,
    )
    assert spec_cme["_runtime_backtest_config"].enforce_sessions is True
    # 调用方提供的 metadata 键必须在重新序列化后保留。
    assert spec_cme["backtest_config"]["metadata"]["extra"] == "preserved"
    assert spec_cme["backtest_config"]["metadata"]["prediction_hash"] == "pred_cme"

    # NYSE 规格（etfs）不得触发投影分支的重新序列化路径——
    # 原始 backtest_config 字典应保持不变。
    bt_etf = get_backtest_config("etfs")
    prices_etf = load_backtest_prices("etfs", max_symbols=2)
    canonical_etf = {
        "version": 2,
        "chapter": "ch18",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 10, "long_short": False},
            "rebalance": {"mode": "engine", "cadence": bt_etf.cadence},
        },
        "backtest_config": {
            "commission": {"rate": 0.0006},
            "slippage": {"rate": 0.0004},
            "metadata": {"chapter": "ch18", "extra": "preserved"},
        },
    }
    spec_etf = ensure_backtest_spec(
        "etfs",
        bt_etf,
        canonical_etf,
        prices=prices_etf,
        prediction_hash="pred_etf",
        initial_cash=1_000_000.0,
    )
    assert spec_etf["_runtime_backtest_config"].enforce_sessions is False
    # 原始字典已保留（未重新序列化）——调用方
    # 传入的键与当前存在的键完全一致。
    assert set(spec_etf["backtest_config"].keys()) == {"commission", "slippage", "metadata"}
    assert spec_etf["backtest_config"]["metadata"]["extra"] == "preserved"
    assert spec_etf["backtest_config"]["metadata"]["prediction_hash"] == "pred_etf"


def test_normalize_prediction_columns_maps_causal_and_legacy_fields() -> None:
    df = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 2)],
            "symbol": ["AAPL"],
            "fold": [0],
            "actual": [0.01],
            "prediction": [0.02],
        }
    )

    normalized = normalize_prediction_columns(df)

    assert "y_score" in normalized.columns
    assert "y_true" in normalized.columns
    assert "fold_id" in normalized.columns
    assert normalized["y_score"].to_list() == [0.02]
    assert normalized["y_true"].to_list() == [0.01]


def test_cost_sensitivity_on_a_risk_overlay_carrier_is_not_read_as_risk_overlay() -> None:
    """ch18 成本敏感性运行即使其载体包含风险覆盖，也应保留自身阶段。

    成本敏感性分析针对风险阶段的获胜策略运行，因此，一旦回测顺序将风险阶段置于成本阶段之前，每条成本记录都会携带风险块。若在读取明确的 ``chapter`` 标签之前先依据该风险块推断，真正进行成本敏感性分析的运行就无法进入 ``cost_sensitivity`` 阶段。以 sp500_equity_option_analytics 的测量为例：在带有 ``trailing_5pct`` 的载体上运行 17 点成本面，登记的 17 行全部被归为 ``risk_overlay``。标签说明调用方正在执行什么；风险块只说明策略包含什么，因此应先读取标签。
    """
    spec = {
        "version": 2,
        "chapter": "ch18",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5},
            "rebalance": {"mode": "engine", "cadence": "weekly_friday_close"},
            "allocation": {"method": "mvo_ledoit_wolf", "top_k": 5},
            "risk": {"name": "trailing_5pct", "position_rules": [{"type": "trailing_stop"}]},
        },
        "backtest_config": {"commission": {"rate": 0.0025}, "slippage": {"rate": 0.0025}},
    }
    assert _infer_stage(spec) == "cost_sensitivity"


def test_risk_overlay_without_a_cost_tag_is_still_a_risk_overlay() -> None:
    """排序调整不得吞掉风险阶段：没有 ch18 标签时，仍应归为 risk_overlay。"""
    spec = {
        "version": 2,
        "chapter": "ch19",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5},
            "allocation": {"method": "mvo_ledoit_wolf", "top_k": 5},
            "risk": {"name": "trailing_5pct", "position_rules": [{"type": "trailing_stop"}]},
        },
        "backtest_config": {"commission": {"rate": 0.0006}, "slippage": {"rate": 0.0004}},
    }
    assert _infer_stage(spec) == "risk_overlay"
