"""为 Ch16–19 回测笔记本加载价格和配置。

处理所有 9 个案例研究的 schema 规范化。

预测并非由此处加载。回测通过 ``CandidateSet`` 确定成员，并在 ``Study`` 上调用 ``run_backtests`` 运行；
该对象会读取预测目录。``load_backtest_predictions`` 曾是本模块加载预测的入口，但仓库中没有任何调用方；
它已被移除，而没有保留为第二条未经运行的路径，因为它应用的排除规则看似强制生效，实际却没有任何调用触达该路径。

函数：
    load_backtest_prices(): 加载并规范化供 DataFeed 使用的价格数据
    build_target_weights(): 将预测 → 组合权重（委托给 utils.signals）
    get_backtest_config(): 从 setup.yaml 提取成本、日历和再平衡配置
    compute_allocator_metrics(): 一次计算 11 项指标的配置器摘要
    compute_dsr_table(): 为所有模型变体计算 DSR（选择偏差核算）
    extract_daily_returns_frame(): 从 BacktestResult 提取日收益
    aggregate_timestamped_returns_to_daily(): 将带时间戳的收益汇总为日收益
    infer_session_alignment(): 判断收益是否需要按交易时段对齐

用法:
    from case_studies.utils.backtest_loaders import (
        load_backtest_prices,
        build_target_weights,
        get_backtest_config,
        compute_allocator_metrics,
        compute_dsr_table,
    )
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import yaml

from case_studies.utils.sp500_price_lineage import adjustment_scale, continuous_adjusted_panel
from utils.artifact_specs import resolve_market_runtime, resolve_market_semantics
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir

if TYPE_CHECKING:
    from ml4t.backtest.result import BacktestResult

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

ALL_CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

MODEL_FAMILIES = ["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"]

# 预测结果中可能表示实体标识符的列
_ENTITY_COLS = {"symbol", "product", "stock_id", "entity", "instrument_id", "asset"}

# 预测结果中可能表示时间标识符的列
_TIME_COLS = {"date", "timestamp", "session_date"}

# 预测结果的规范化输出 schema
_PRED_SCHEMA = ["timestamp", "symbol", "y_score", "y_true", "fold_id", "model_id", "source"]

# 使用向量化（非 Engine）回测的案例研究
VECTORIZED_CASE_STUDIES = {"us_firm_characteristics", "sp500_options"}


@cache
def _load_backtest_preset_config(case_study_id: str) -> dict:
    """若存在，则加载案例研究的回测预设。"""
    case_dir = get_case_study_dir(case_study_id)
    path = case_dir / "config" / "backtest" / "base.yaml"
    if not path.exists():
        return {}
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _preset_requests_quotes(case_study_id: str) -> bool:
    """当回测预设要求 bid/ask 列时返回 True。"""
    preset = _load_backtest_preset_config(case_study_id)
    feed = preset.get("feed", {})
    execution = preset.get("execution", {})
    return bool(feed.get("bid_col") or feed.get("ask_col")) or (
        execution.get("execution_price") in {"bid", "ask", "quote_mid", "quote_side"}
        or execution.get("mark_price") in {"bid", "ask", "quote_mid", "quote_side"}
    )


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class BacktestConfig:
    """从 setup.yaml 提取的回测配置。"""

    case_study_id: str
    primary_label: str
    label_buffer: str
    calendar: str
    cadence: str
    execution_delay: str
    commission_bps: float  # 规范化后的单一数值（区间中点）
    slippage_bps: float  # 估算滑点
    costs_class: str  # "material" 或 "negligible"
    long_short: bool
    holdout_start: str
    holdout_end: str
    n_splits: int
    raw_costs: dict  # setup.yaml 中原始的 costs 区块
    min_weight_change: float = 0.005  # 引擎再平衡阈值（小于此值则跳过）
    min_trade_value: float = 100.0  # 引擎再平衡阈值（小于此美元金额则跳过）
    initial_cash: float = 100_000.0  # SSOT — 从 setup.yaml::execution.initial_cash 读取
    share_type: str = "integer"  # SSOT — 从 setup.yaml::execution.share_type 读取
    # 按标签设置的决策频率，来自 setup.yaml::decision.cadence_by_label。上方的 `cadence` 是案例研究默认值，
    # 未指定标签的调用方仍会使用该值。若案例研究的标签跨度不同，就不能让它们都在同一网格上交易：持有 5 天预测
    # 21 个交易时段并非该标签描述的策略，这样该标签衡量的也不是回测实际交易过的内容。
    cadence_by_label: dict[str, str] = field(default_factory=dict)

    def cadence_for(self, label: str | None = None) -> str:
        """返回 ``label`` 对应的决策频率；未指定时回退到案例研究默认值。

        ``cadence_by_label`` 中没有对应条目的标签会按 ``cadence`` 交易，因此不声明任何内容时，行为与此前的单一频率
        完全一致。
        """
        if not label:
            return self.cadence
        return self.cadence_by_label.get(label, self.cadence)


def load_contract_specs_from_yaml(yaml_path: Path | None = None):
    """从 YAML 加载期货合约规格，并根据 tick value 推导乘数。"""
    from ml4t.backtest import AssetClass, ContractSpec

    if yaml_path is None:
        repo_root = Path(__file__).resolve().parents[2]  # case_studies/utils/ → 仓库根目录
        candidates = [
            repo_root / "data" / "futures" / "market" / "futures_specs.yaml",
            repo_root / "data" / "futures" / "futures_specs.yaml",
            repo_root / "data" / "_archive" / "config" / "futures_specs.yaml",
        ]
        yaml_path = next((path for path in candidates if path.exists()), candidates[0])

    with yaml_path.open() as f:
        raw = yaml.safe_load(f)

    specs = {}
    for symbol, info in raw["products"].items():
        init_pct = info.get("initial_margin_pct")
        maint_pct = info.get("maintenance_margin_pct")
        if (init_pct is None) != (maint_pct is None):
            raise ValueError(
                f"{symbol}: must specify both initial_margin_pct and "
                f"maintenance_margin_pct or neither "
                f"(got init={init_pct}, maint={maint_pct})"
            )
        margin_pct = (init_pct, maint_pct) if init_pct is not None else None
        specs[symbol] = ContractSpec(
            symbol=symbol,
            asset_class=AssetClass.FUTURE,
            multiplier=info["tick_value"] / info["tick_size"],
            tick_size=info["tick_size"],
            margin_pct=margin_pct,
        )
    return specs


def load_futures_market_contract(products: list[str]) -> dict:
    """解析 CME 产品面向读取方可见的换月和到期规则。"""
    repo_root = Path(__file__).resolve().parents[2]
    market_config = yaml.safe_load(
        (repo_root / "data" / "futures" / "market" / "config.yaml").read_text()
    )
    product_specs = yaml.safe_load(
        (repo_root / "data" / "futures" / "market" / "futures_specs.yaml").read_text()
    )["products"]
    if market_config.get("roll_type") != "v":
        raise ValueError("CME backtesting requires the volume-rolled continuous series")
    missing = sorted(set(products) - set(product_specs))
    if missing:
        raise ValueError(f"CME products have no expiry specification: {missing}")
    expiry = {}
    for product in sorted(set(products)):
        spec = product_specs[product]
        if not spec.get("expiry_rule") or not spec.get("contract_months"):
            raise ValueError(f"{product} has an incomplete expiry specification")
        expiry[product] = {
            "contract_months": list(spec["contract_months"]),
            "expiry_rule": str(spec["expiry_rule"]),
        }
    return {
        "entity_key": "product",
        "contract_position": 0,
        "roll": {
            "type": "volume",
            "decision_information": "previous_session_volume",
            "adjustment": "multiplicative_ratio",
            "price_identity": "adj_close=raw_close*cum_ratio",
        },
        "expiry": {
            "engine_behavior": "continuous_front_contract_has_no_delivery_event",
            "products": expiry,
        },
    }


# ---------------------------------------------------------------------------
# 预测数据加载
# ---------------------------------------------------------------------------


def _detect_entity_col(df: pl.DataFrame) -> str | None:
    """从 DataFrame 中识别实体列。"""
    for col in _ENTITY_COLS:
        if col in df.columns:
            return col
    return None


def _detect_time_col(df: pl.DataFrame) -> str | None:
    """从 DataFrame 中识别时间列。"""
    for col in _TIME_COLS:
        if col in df.columns:
            return col
    return None


# ---------------------------------------------------------------------------
# 价格数据加载
# ---------------------------------------------------------------------------

# 各案例研究的价格规范化配置
_PRICE_CONFIG = {
    "etfs": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "etfs",
        "drop_cols": [],
    },
    "crypto_perps_funding": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "crypto_perps",
        "drop_cols": [
            "premium_index_open",
            "premium_index_high",
            "premium_index_low",
            "premium_index_close",
        ],
    },
    "nasdaq100_microstructure": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "nasdaq100_bars",
        "drop_cols": [],
    },
    "sp500_equity_option_analytics": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "sp500_daily_bars",
        # 回测成交使用的正是经过拆股和股息调整的序列；02_labels 通过该序列为每个标签计算收益
        # （在 ``sec_id`` 范围内使用 ``close * adj_factor``）。按未复权收盘价计算，2017–2021 年有 92 个交易时段的
        # 变动超过 30%，实际是公司行为而非价格变化：GE 因 1-for-8 反向拆股上涨 +677%，NVDA 和 NEE 因 4-for-1
        # 拆股分别下跌 -75% 和 -75%；这些变动都会计入 P&L。
        "price_lineage": "sp500_daily_bars",
        "drop_cols": [
            "sec_id",
            "adj_factor",
            "vol_adj_factor",
            "adjustment_factor",
            "adjustment_reason",
        ],
    },
    "us_firm_characteristics": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": None,  # 无 OHLCV — 十分位组合使用 ret 列
        "ohlcv": False,
        # 无加载器 — 使用已物化的 prices.parquet（仅有收益，没有 OHLCV 来源）
        "drop_cols": [],
    },
    "fx_pairs": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "fx_pairs",
        "drop_cols": [],
    },
    "cme_futures": {
        "entity_col": "product",
        "time_col": "session_date",
        "close_col": "adj_close",
        "ohlcv": True,
        "loader": "cme_futures",
        # 回测成交使用经过换月调整的序列（连续 PnL）；将 adj_* → OHLC 基础列，并删除原始期限结构序列和换月乘数。
        "rename_cols": {
            "adj_open": "open",
            "adj_high": "high",
            "adj_low": "low",
            "adj_close": "close",
        },
        "drop_cols": [
            "raw_open",
            "raw_high",
            "raw_low",
            "raw_close",
            "cum_ratio",
            "bar_count",
            "session_start",
            "session_end",
        ],
        "filter": {"tenor": 0},  # 仅限最近月合约
    },
    "sp500_options": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "underlying_price",  # 没有标准 OHLCV
        "ohlcv": False,
        "loader": "sp500_options_straddles",
        "drop_cols": ["qc_any_estimated_iv"],
    },
    "us_equities_panel": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "adj_close",
        "ohlcv": True,
        "loader": "us_equities",
        "rename_cols": {
            "adj_open": "open",
            "adj_high": "high",
            "adj_low": "low",
            "adj_close": "close",
            "adj_volume": "volume",
        },
        # 在 adj_ 重命名前删除原始 OHLCV 列，避免产生重复列
        "drop_cols": [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "ex-dividend",
            "split_ratio",
            "returns",
            "adv_21d",
        ],
    },
}


@cache
def _sp500_daily_bars_scale() -> pl.DataFrame:
    """基于完整的 bar 历史一次性解析回溯调整比例。

    传给该规则的面板已经通过 ``start_date`` / ``end_date`` 下推缩小范围，但调整比例不能据此缩小：它取决于
    某个 ticker 的所有分段以及哪一行是其最后一行；若从窗口内推导，同一交易时段的价格就会因查询范围不同而变化。
    """
    from data import load_sp500_daily_bars

    return adjustment_scale(load_sp500_daily_bars())


def _sp500_daily_bars_lineage(df: pl.DataFrame) -> pl.DataFrame:
    return continuous_adjusted_panel(df, scale=_sp500_daily_bars_scale())


# 面板 spec 可请求的具名价格谱系规则；在删除该规则读取的任何列之前应用。
_PRICE_LINEAGE = {"sp500_daily_bars": _sp500_daily_bars_lineage}


def _load_via_canonical(
    loader_name: str,
    max_symbols: int = 0,
    frequency: str = "",
    include_quotes: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """分派到规范数据加载器，而不是读取 prices.parquet。"""
    if loader_name == "etfs":
        from data import load_etfs

        return load_etfs(max_symbols=max_symbols, start_date=start_date, end_date=end_date)
    if loader_name == "crypto_perps":
        from data import load_crypto_perps

        return load_crypto_perps(
            frequency="8h",
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "fx_pairs":
        from data import load_fx_pairs

        return load_fx_pairs(
            frequency="daily",
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "cme_futures":
        from data import load_cme_futures

        return load_cme_futures(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "sp500_daily_bars":
        from data.equities.loader import load_sp500_daily_bars

        return load_sp500_daily_bars(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "sp500_options_straddles":
        from data import load_sp500_options_straddles

        return load_sp500_options_straddles(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "us_equities":
        from data import load_us_equities

        return load_us_equities(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "nasdaq100_bars":
        from data.equities.loader import load_nasdaq100_bars

        # 本案例研究所采用的 bar 频率。需要更粗网格的调用方应显式请求；默认值不得静默重采样，否则就会像之前那样，
        # 十五分钟回测持有一个分钟级标签从未预测过的周期（#187）。
        freq = frequency or "1m"
        return load_nasdaq100_bars(
            frequency=freq,
            max_symbols=max_symbols,
            include_quotes=include_quotes,
            start_date=start_date,
            end_date=end_date,
        )
    msg = f"Unknown loader: {loader_name}"
    raise ValueError(msg)


def load_backtest_prices(
    case_study_id: str,
    max_symbols: int = 0,
    frequency: str = "",
    include_quotes: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载并规范化供 DataFeed 使用的价格数据。

    对于常规案例研究，返回包含 [timestamp, symbol, open, high, low, close, volume] 列的 DataFrame；特殊案例则返回
    案例研究专属列（us_firm：ret，sp500_options：instrument 级别）。


    参数:
        case_study_id: 案例研究标识符
        max_symbols: 限制资产池规模（0 = 全部）
        frequency: 对由加载器读取的案例研究覆盖 bar 频率（例如 "1m"、"15m"、"1h"）。空字符串表示使用
            案例研究的默认频率。
        include_quotes: 若为 True，则包含 bid/ask OHLCV 列（仅适用于由加载器读取的数据）。用于基于 bid/ask
            感知执行的风险层止损监控。
        start_date: 可选下界（``YYYY-MM-DD``），会下推到 parquet 读取，以便裁剪 row group。调用方 SHOULD
            传入规范的 ``(cs, label, split)`` 时间窗口，使内存使用量随窗口而非完整历史规模变化。若要从
            ``canonical_window`` 解析该窗口，可使用便捷函数 ``load_backtest_prices_for``。
        end_date: 可选上界（``YYYY-MM-DD``），会下推到 parquet 读取。

    返回值:
        已规范化、可供 DataFeed 使用的价格 DataFrame
    """
    config = dict(_PRICE_CONFIG[case_study_id])
    runtime = resolve_market_runtime(case_study_id)
    if runtime:
        for key in ("entity_col", "time_col", "close_col", "ohlcv", "loader", "prices_file"):
            if runtime.get(key) is not None:
                config[key] = runtime[key]
        if "drop_cols" in runtime:
            config["drop_cols"] = list(runtime["drop_cols"])
        if "rename_cols" in runtime:
            config["rename_cols"] = dict(runtime["rename_cols"])
        if "filter" in runtime:
            config["filter"] = dict(runtime["filter"])

    effective_frequency = frequency or str(runtime.get("frequency", ""))
    effective_include_quotes = (
        include_quotes
        or bool(runtime.get("include_quotes", False))
        or _preset_requests_quotes(case_study_id)
    )
    loader_name = config.get("loader")

    # 分派到规范加载器——避免大多数案例研究依赖已物化的 prices.parquet。
    if loader_name:
        df = _load_via_canonical(
            loader_name,
            max_symbols,
            effective_frequency,
            effective_include_quotes,
            start_date=start_date,
            end_date=end_date,
        )
        # 应用加载后的筛选条件（例如 CME 最近月合约：tenor=0）
        if "filter" in config:
            for col, val in config["filter"].items():
                df = df.filter(pl.col(col) == val)
    else:
        # 文件读取回退：US Firms（仅收益）和 SP500 Options（跨式期权）。
        # 延迟应用日期筛选，以便触发 parquet row group 裁剪。
        case_dir = get_case_study_dir(case_study_id)
        prices_file = config.get("prices_file", "prices.parquet")
        prices_path = case_dir / "labels" / prices_file
        lf = pl.scan_parquet(prices_path)
        if "filter" in config:
            for col, val in config["filter"].items():
                lf = lf.filter(pl.col(col) == val)
        # 日期下推——解析并采用与 dtype 匹配的比较方式
        if start_date or end_date:
            ts_col = config.get("time_col", "timestamp")
            if ts_col not in lf.collect_schema().names():
                ts_col = "timestamp" if "timestamp" in lf.collect_schema().names() else "date"
            ts_type = lf.collect_schema()[ts_col]
            tz = getattr(ts_type, "time_zone", None)
            is_date = ts_type == pl.Date
            if start_date:
                lit = (
                    pl.lit(start_date).str.to_date()
                    if is_date
                    else pl.lit(start_date).str.to_datetime()
                )
                if tz and not is_date:
                    lit = lit.dt.replace_time_zone(tz)
                lf = lf.filter(pl.col(ts_col) >= lit)
            if end_date:
                if is_date:
                    lf = lf.filter(pl.col(ts_col) <= pl.lit(end_date).str.to_date())
                else:
                    end_lit = pl.lit(end_date).str.to_datetime()
                    if tz:
                        end_lit = end_lit.dt.replace_time_zone(tz)
                    lf = lf.filter(pl.col(ts_col) < end_lit + pl.duration(days=1))
        df = lf.collect()

    # 在 drop_cols 删除规则所需的列之前先解析价格谱系
    if "price_lineage" in config:
        df = _PRICE_LINEAGE[config["price_lineage"]](df)

    # 删除不需要的列
    drop = [c for c in config.get("drop_cols", []) if c in df.columns]
    if drop:
        df = df.drop(drop)

    # 应用重命名（us_equities 的 adj_ 列）
    if "rename_cols" in config:
        renames = {k: v for k, v in config["rename_cols"].items() if k in df.columns}
        if renames:
            df = df.rename(renames)

    # 若 close 列名不标准，则重命名
    close_col = config.get("close_col")
    if close_col and close_col != "close" and close_col in df.columns:
        df = df.rename({close_col: "close"})

    # 将 entity 重命名为 symbol
    entity_col = config["entity_col"]
    if entity_col not in df.columns:
        detected_entity = _detect_entity_col(df)
        if detected_entity is None:
            msg = f"No entity column found for {case_study_id}. Columns: {df.columns}"
            raise KeyError(msg)
        entity_col = detected_entity
    if entity_col != "symbol" and entity_col in df.columns:
        df = df.rename({entity_col: "symbol"})

    # 确保 symbol 为 String 类型
    if "symbol" in df.columns and df.schema["symbol"] != pl.String:
        df = df.with_columns(pl.col("symbol").cast(pl.String))

    # 将 time 重命名为 timestamp，并转换为 Datetime
    time_col = config["time_col"]
    if time_col not in df.columns:
        detected_time = _detect_time_col(df)
        if detected_time is None:
            msg = f"No time column found for {case_study_id}. Columns: {df.columns}"
            raise KeyError(msg)
        time_col = detected_time
    if time_col != "timestamp" and time_col in df.columns:
        df = df.rename({time_col: "timestamp"})

    if df.schema["timestamp"] == pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    elif hasattr(df.schema["timestamp"], "time_zone") and df.schema["timestamp"].time_zone:
        df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

    # 删除不再需要的筛选列（例如 CME 的 position）
    if "filter" in config:
        for col in config["filter"]:
            if col in df.columns:
                df = df.drop(col)

    # 资产池缩减统一使用本仓库其他所有缩减操作都会调用的规则。
    # 此处替换的本地版本只按行数排序；相同时再按 DataFrame 行序打破并列，不同调用方之间并不稳定：
    # us_firm_characteristics 面板中有 423 家公司恰好各有 300 行，因此这里缩减到 20 家与 04_evaluation 缩减到
    # 20 家时，二者入选名单中二十家仅有一家相同。
    if max_symbols > 0 and "symbol" in df.columns:
        top_symbols = top_entities(df, max_symbols, "symbol")
        df = df.filter(pl.col("symbol").is_in(pl.Series("symbol", top_symbols).implode()))

    return df.sort("timestamp", "symbol")


@cache
def _load_case_setup_yaml(case_study_id: str) -> dict:
    """缓存读取案例研究的 setup.yaml；文件缺失时返回 {}。"""
    setup_path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    if not setup_path.exists():
        return {}
    with setup_path.open() as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def warmup_periods_for(case_study_id: str) -> int:
    """从 setup.yaml 解析每个案例研究的预热周期数。

    返回 ``max(execution.allocator_lookback, max sweep allocator
    {vol_window, lookback})``。取代硬编码常量 ``warmup_periods=126``；该常量此前要求调用方手动与日频默认值绑定，
    而非日频案例研究需要不同的 bar 数（crypto 为 240，nasdaq100 为 520，us_firm 为 12）。

    未声明配置器窗口时返回 0（此时 ``load_backtest_prices_for`` 的无上限回退会完全跳过前缀天数计算）。
    """
    setup = _load_case_setup_yaml(case_study_id)
    execution = setup.get("execution") or {}
    candidates: list[int] = []
    base = execution.get("allocator_lookback")
    if base is not None:
        candidates.append(int(base))
    backtest = setup.get("backtest") or {}
    sweep = backtest.get("sweep") or {}
    allocators = sweep.get("allocators") or []
    for alloc in allocators:
        if not isinstance(alloc, dict):
            continue
        for key in ("vol_window", "lookback"):
            value = alloc.get(key)
            if value is not None:
                candidates.append(int(value))
    return max(candidates) if candidates else 0


# 每个配置器回看窗口 bar 对应的日历天数，按 setup.yaml 中的 cadence / bar_frequency 标记索引。
# 日频采用 1.5×，以覆盖周末和市场假日；日内频率只按交易时间计算
#（无需额外覆盖周末，因为价格加载器的 start_date 筛选只会看到实际存在的时间戳）。月末频率近似按
# 一个日历月的间隔计算。
_CADENCE_CALENDAR_DAYS_PER_PERIOD: dict[str, float] = {
    # 日频
    "daily_close": 1.5,
    "daily_ny_close": 1.5,
    # 周频
    "weekly_friday_close": 7.0,
    "weekly_friday": 7.0,
    # 8 小时资金费率
    "8_hour_funding_aligned": 1.0 / 3.0,
    # 日内股票微观结构：每个 RTH 交易日约有 26 根十五分钟 bar；乘以 1.4 以覆盖周末。
    "15_minute": (1.0 / 26.0) * 1.4,
    # 双周：每隔一个 ISO 周，用于跨度约为 10 个交易时段的标签
    "biweekly": 14.0,
    "biweekly_friday_close": 14.0,
    # 月末频率
    "monthly_month_end": 31.0,
}


# 1970-01-05 星期一，是 Unix epoch 当日或之后的第一个星期一；此处以天数表示。双周日程的奇偶性从此处计算，
# 因而只取决于日历，不受调用方恰好加载了哪个窗口影响。
_BIWEEKLY_EPOCH_DAY = 4


def _calendar_days_per_period(case_study_id: str, label: str | None = None) -> float:
    """返回此案例研究和标签对应的每个配置器窗口 bar 所跨的日历天数。

    读取 ``decision.entry_cadence``（或 ``decision.cadence`` 或
    ``decision.bar_frequency``），并允许通过 ``decision.entry_cadence_by_label`` / ``decision.cadence_by_label``
    按标签覆盖；返回预热前缀加载时用于向前回退 start_date 的日历天数乘数。无法识别频率标记时回退到日频 1.5×
    经验规则，这是未知案例研究的旧行为。

    标签会影响结果，因为预热前缀必须按配置器所用的 bar 覆盖其回看窗口：隔周交易的标签需要的日历跨度是每周交易
    相同回看长度的两倍；前缀不足会静默缩短配置器拟合所使用的窗口。
    """
    setup = _load_case_setup_yaml(case_study_id)
    decision = setup.get("decision") or {}
    cadence = (
        decision.get("entry_cadence") or decision.get("cadence") or decision.get("bar_frequency")
    )
    if label:
        by_label = decision.get("entry_cadence_by_label") or decision.get("cadence_by_label") or {}
        cadence = by_label.get(label, cadence)
    if cadence and cadence in _CADENCE_CALENDAR_DAYS_PER_PERIOD:
        return _CADENCE_CALENDAR_DAYS_PER_PERIOD[cadence]
    return 1.5


def load_backtest_prices_for(
    case_study_id: str,
    label: str,
    split: Literal["validation", "holdout"] = "validation",
    warmup_periods: int = 0,
    **kwargs,
) -> pl.DataFrame:
    """加载经过窗口预筛选的价格：``canonical_window(case_study_id, label, split)``。

    当 ``warmup_periods > 0`` 时，不限制加载窗口的起始位置，使滚动波动率配置器（``inverse_vol`` /
    ``risk_parity`` / ``hrp`` / ``mvo_ledoit_wolf``）能够读取窗口前的历史数据，并在首次再平衡时生成
    基于数据的权重，而不是回退到以中位数填充的预热值。窗口末尾始终不超过规范窗口的末尾；引擎的 port_ret
    只覆盖预测所对应的再平衡时间戳，因此配置器滚动窗口会使用额外的前缀历史，但这些数据不会进入收益汇总。

    参数:
        case_study_id: 案例研究标识符。
        label: 目标标签（例如 ``"fwd_ret_21d"``）。
        split: 默认 ``"validation"``，表示各折窗口的并集；或 ``"holdout"``，表示
            ``setup.yaml::evaluation.{holdout_start,
            holdout_end}``。
        warmup_periods: 配置器所需的窗口前周期数（通常为 ``strategy.allocation.vol_window`` 或
            ``lookback``）。大于 0 时，取消加载窗口的起始限制，使 parquet 读取返回截至规范窗口末尾的完整前缀。
            为 0（默认值）时，只加载规范窗口。
        **kwargs: 传递给 :func:`load_backtest_prices`（``max_symbols``、``frequency``、``include_quotes``）。
            ``kwargs`` 中显式提供的 ``start_date`` 或 ``end_date`` 优先于规范窗口。
    """
    import math
    from datetime import timedelta

    from case_studies.utils.cv_window import canonical_window

    win = canonical_window(case_study_id, label, split=split)
    if win is not None:
        kwargs.setdefault("end_date", win[1].isoformat())
        if warmup_periods <= 0:
            kwargs.setdefault("start_date", win[0].isoformat())
        else:
            # 限定预热范围：将 start_date 按约 ``warmup_periods`` 个配置器回看窗口 bar 向前回退，
            # 并使用 ``_CADENCE_CALENDAR_DAYS_PER_PERIOD`` 中各案例研究的频率乘数换算为日历天数。日频采用 1.5×
            #（覆盖周末和假日），周频 7×，月频 31×，8h 约 0.33×，15 分钟约 0.054×。此前统一使用 1.5×，
            # 导致日内 nasdaq100_microstructure 案例约多分配 50×（520 个周期 × 15 分钟 bar）。
            # ``math.ceil`` 不可省略：浮点运算截断（例如 ``520 * (1.0/26.0) * 1.4`` 可能得到 27.999...）
            # 会在日内案例中静默地少提供一个 bar 的预热窗口。至少回退 7 天可确保 parquet 读取覆盖完整日历周，
            # 即使 ``warmup_periods`` 很小（例如月频 us_firm 的 12 个周期）也是如此。
            cal_per_period = _calendar_days_per_period(case_study_id, label)
            prefix_days = max(math.ceil(warmup_periods * cal_per_period), 7)
            kwargs.setdefault("start_date", (win[0] - timedelta(days=prefix_days)).isoformat())

    # 预热前缀是本次交易资产池的额外历史，不是另一个资产池。`max_symbols` 会保留行数最多的实体，因此若传入带前缀的面板，
    # 预热数据会决定*哪些*标的留下：在窗口前有报价、但窗口内数据稀少的名称，会排在只在窗口内有报价的名称之前。
    # 于是同一流程的两个阶段会缩减出相同的*数量*、却得到不同的*集合*；`sp500_equity_option_analytics/16_risk_management`
    # 曾遇到这种情况：与 `14_backtest` 写入的 spec 对照，声明 21 个、面板中也有 21 个，但摘要不同；
    # 交易资产池检查因此停止运行，而没有把投资组合登记到另一个身份下。
    #
    # 因此，资产池应依据本次交易窗口选择，并将带前缀的读取结果缩减到该资产池。只有缩减运行会进入这里：生产环境
    # 传入 `max_symbols=0`，因此会跳过此分支。
    if warmup_periods > 0 and win is not None and int(kwargs.get("max_symbols") or 0) > 0:
        window_only = dict(kwargs, start_date=win[0].isoformat())
        universe = (
            load_backtest_prices(case_study_id, **window_only)["symbol"].unique().sort().to_list()
        )
        prefixed = load_backtest_prices(case_study_id, **dict(kwargs, max_symbols=0))
        return prefixed.filter(pl.col("symbol").is_in(universe))
    return load_backtest_prices(case_study_id, **kwargs)


# ---------------------------------------------------------------------------
# 按日历解析交易日程
# ---------------------------------------------------------------------------


_CADENCE_UNIT_SECONDS = {
    "min": 60,
    "minute": 60,
    "hour": 3600,
    "h": 3600,
}


def _intraday_cadence_interval(cadence: str) -> timedelta | None:
    """返回频率标记所指的时间间隔；若不表示日内间隔，则返回 None。

    标记格式为 `<n>_<unit>`，后面可以带限定词，例如 `15_minute`、`4_hour`、
    `8_hour_funding_aligned`。无法按此格式解析的值（`daily_close`、`monthly_month_end`）不属于日内频率，
    由上层调用方处理。
    """
    parts = cadence.split("_")
    if len(parts) < 2 or not parts[0].isdigit():
        return None
    seconds = _CADENCE_UNIT_SECONDS.get(parts[1])
    if seconds is None:
        return None
    return timedelta(seconds=int(parts[0]) * seconds)


def _on_the_clock(ts: pl.Series, interval: timedelta) -> pl.Series:
    """返回一天中时刻距离午夜正好经过整数个 ``interval`` 的时间戳。"""
    seconds = int(interval.total_seconds())
    return (
        pl.DataFrame({"ts": ts})
        .filter(
            (
                pl.col("ts").dt.hour().cast(pl.Int64) * 3600
                + pl.col("ts").dt.minute().cast(pl.Int64) * 60
                + pl.col("ts").dt.second().cast(pl.Int64)
            )
            % seconds
            == 0
        )
        .get_column("ts")
    )


def resolve_rebalance_timestamps(
    available_timestamps: pl.Series,
    cadence: str,
    calendar: str = "NYSE",
) -> pl.Series:
    """根据频率、日历和可用数据解析精确的再平衡时间戳。

    此函数不计算经过的秒数，也不按固定间隔逐步推进，而是选择符合声明日程的实际时间戳：

    - ``monthly_month_end`` → 每个日历月中最后一个可用时间戳
    - ``weekly_friday_close`` / ``weekly_friday`` → 每个 ISO 周中最后一个可用时间戳
      （通常为周五；若周五是假日，则为周四）
    - ``daily_*`` 及未指定时间间隔的更粗频率 → 每个可用时间戳
    - ``8_hour_*`` / ``15_minute`` 以及其他固定间隔频率 → 按该间隔构造时钟上的时点，而不是假定数据已符合要求。
      本条曾写作 "every available timestamp ... already at the correct granularity"，但 nasdaq100_microstructure
      不满足这一前提；自公开提交 ``83141459`` 起，下面的分支会构造日程，而文档当时尚未同步更新。

    参数
    ----------
    available_timestamps : pl.Series
        来自预测或价格数据的已排序唯一时间戳。
    cadence : str
        setup.yaml 中声明的再平衡频率。
    calendar : str
        交易日历名称（供后续交易时段筛选使用）。

    返回值
    -------
    pl.Series
        符合声明日程的 available_timestamps 子集。
    """
    if available_timestamps.is_empty():
        return available_timestamps

    ts = available_timestamps.unique().sort()

    if cadence == "monthly_month_end":
        # 每个日历月中的最后一个可用交易时段
        df = pl.DataFrame({"ts": ts}).with_columns(
            year=pl.col("ts").dt.year(),
            month=pl.col("ts").dt.month(),
        )
        month_ends = (
            df.group_by("year", "month").agg(pl.col("ts").max().alias("rebal_ts")).sort("rebal_ts")
        )
        return month_ends["rebal_ts"]

    if cadence in {"weekly", "weekly_friday", "weekly_friday_close"}:
        # 每个 ISO 周中的最后一个可用交易时段
        df = pl.DataFrame({"ts": ts}).with_columns(
            iso_year=pl.col("ts").dt.iso_year(),
            iso_week=pl.col("ts").dt.week(),
        )
        week_ends = (
            df.group_by("iso_year", "iso_week")
            .agg(pl.col("ts").max().alias("rebal_ts"))
            .sort("rebal_ts")
        )
        return week_ends["rebal_ts"]

    if cadence in {"biweekly", "biweekly_friday_close"}:
        # 每隔一个 ISO 周，选取该周最后一个可用交易时段。
        #
        # 奇偶性按已经过的日历周计算，而不是按解析后列表中的位置计算，也不使用 `iso_year * 53 + iso_week`。
        # 按位置计数会导致交错：若调用方加载的窗口晚一周开始，再平衡就会恰好落在另一窗口跳过的那些周，
        # 因而同一策略会根据读取的历史长度注册出两种日程。`* 53` 计数器的问题更隐蔽——大多数 ISO 年有 52 周，
        # 因此跨年时它会多跳两周，静默地产生 7 天或 21 天的间隔。
        #
        # 从固定星期一开始计算经过的周数，天然连续，且不受窗口范围影响。
        df = pl.DataFrame({"ts": ts}).with_columns(
            iso_year=pl.col("ts").dt.iso_year(),
            iso_week=pl.col("ts").dt.week(),
        )
        week_ends = (
            df.group_by("iso_year", "iso_week")
            .agg(pl.col("ts").max().alias("rebal_ts"))
            .with_columns(
                # 该时间戳所在 ISO 周的星期一；以相对 epoch 星期一经过的整周数表示。
                elapsed_weeks=(
                    pl.col("rebal_ts").cast(pl.Date).cast(pl.Int32)
                    - (pl.col("rebal_ts").dt.weekday() - 1)
                    - _BIWEEKLY_EPOCH_DAY
                )
                // 7
            )
            .filter(pl.col("elapsed_weeks") % 2 == 0)
            .sort("rebal_ts")
        )
        return week_ends["rebal_ts"]

    interval = _intraday_cadence_interval(cadence)
    if interval is not None:
        # 显式构造日程，而不是假定面板本身已经符合日程。
        #
        # 此分支过去对所有日内频率都原样返回 `ts`，依据的注释是 "the data is already at the correct granularity"。
        # 但没有代码检查这一前提，而且 nasdaq100_microstructure 并不满足：其预测面板包含每一分钟，
        # 因此声明十五分钟频率后仍会每分钟决策，回测交易频率比配置高十五倍。
        # 显式构造日程可使配置声明具有决定性，并确保任何分辨率的面板都会产生相同日程；这正是 Ch18 频率扫描所需，
        # 因为扫描各组之间只改变这个标记。
        #
        # 按时钟对齐，而非按交易时段的第一行对齐。`03_financial_features.py` 已将该网格称为决策网格
        #（`minute % 15 == 0`），读者也能明确描述：十五分钟频率每个交易时段都在整刻决策，
        # 不受面板开始时间或提前收市影响。若改为对齐第一条可用记录，那么开始于 10:31 的面板——本案例正是如此，
        # 因为特征计算要先支付一个小时的预热——会在 10:31、10:46、11:01 决策，与案例研究中的其他网格描述都不一致。
        return _on_the_clock(ts, interval)

    # 日频及未指定具体间隔的更粗频率：每个时间戳都是有效时点。
    return ts


# ---------------------------------------------------------------------------
# 再平衡抽稀
# ---------------------------------------------------------------------------


@cache
def get_rebalance_step(case_study: str, label: str) -> int:
    """返回 setup.yaml 中声明的逐标签向量化回测抽稀步长。

    该步长表示每笔交易前推进多少个日程时点，以避免持有期重叠。它是（案例研究，标签）组合的设计期属性，
    在各案例研究的 ``config/setup.yaml`` 中通过 ``labels.rebalance_step`` 声明。运行时不会推断该值。

    参数
    ----------
    case_study : str
        案例研究标识符（例如 ``"sp500_options"``）。
    label : str
        标签名称（例如 ``"ret_to_expiry"``）。

    返回值
    -------
    int
        再平衡步长（>= 1）。

    抛出异常
    ------
    KeyError
        若 setup.yaml 中缺少 ``labels.rebalance_step[label]``。
        新标签必须显式注册。
    """
    # 始终从 CASE_STUDIES_DIR 下读取事实来源 setup.yaml，而不是读取被 ML4T_OUTPUT_DIR 重定向的
    # get_case_study_dir() 路径：再平衡步长声明属于配置而非输出，测试必须读取实际配置值。
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    steps = (setup.get("labels") or {}).get("rebalance_step") or {}
    if label not in steps:
        raise KeyError(
            f"labels.rebalance_step[{label!r}] not declared in "
            f"case_studies/{case_study}/config/setup.yaml. Add it explicitly — "
            f"the step is (schedule cadence, label horizon)-dependent and must "
            f"not be inferred at runtime."
        )
    step = int(steps[label])
    if step < 1:
        raise ValueError(
            f"labels.rebalance_step[{label!r}] = {step!r} in "
            f"case_studies/{case_study}/config/setup.yaml — must be >= 1."
        )
    return step


def resolved_rebalance_step(rebalance_spec: dict | None, case_study: str, label: str) -> int:
    """本次运行实际执行的步长；若 spec 中记录了该值，则以 spec 为准。

    `setup.yaml` 可以修改，而 spec 不会随之改变。若执行时从 setup.yaml 读取步长，就可能出现运行哈希记录一个步长、
    实际交易却使用另一个步长的情况——只要在计算哈希与运行之间编辑文件，就不会留下任何提示。spec 是实际运行的记录，
    因此执行时读取 spec；对于步长尚未纳入身份的旧 spec，则回退到 setup.yaml。
    """
    if rebalance_spec and "step" in rebalance_spec:
        step = int(rebalance_spec["step"])
        if step < 1:
            raise ValueError(f"strategy.rebalance.step must be >= 1, got {step}")
        return step
    return get_rebalance_step(case_study, label)


def resolve_decision_schedule(
    available_timestamps: pl.Series,
    cadence: str,
    step: int = 1,
    calendar: str = "NYSE",
) -> pl.Series:
    """策略作出决策的时间戳：按频率每次推进 ``step`` 个时点。

    频率和步长共同确定日程，因此需要成对解析。对于日内频率，步长会并入时间间隔：每次推进八小时、步长为三，
    解析结果就是每二十四小时一个时点，而不是对已解析的时点序列调用 `gather_every`。在完整面板上两种做法结果相同，
    但在真实面板上会不同：`gather_every` 按行计数，场地故障若导致一个时点缺失，其后的每个决策时间都会永久移到
    不同的日内时刻；较短的交易时段也会造成同样的问题。这样，24 小时策略选择的资金费率时点就取决于数据缺口，
    而不是策略本身。

    日频及更粗频率仍按行计数。此时一个时点就是一个交易时段，正是步长要计数的单位；而把步长并入月度间隔，本身
    就不是一种时间长度。
    """
    if step < 1:
        raise ValueError(f"rebalance step must be >= 1, got {step}")
    interval = _intraday_cadence_interval(cadence)
    if interval is not None:
        return _on_the_clock(available_timestamps.unique().sort(), interval * step)
    schedule = resolve_rebalance_timestamps(available_timestamps, cadence, calendar)
    return schedule.gather_every(step) if step > 1 else schedule


@cache
def declares_rebalance_step(case_study: str) -> bool:
    """*case_study* 是否为任意标签声明了 ``labels.rebalance_step``？

    逐标签查询见 :func:`declared_rebalance_step`。此函数判断整个案例研究是否声明过步长；之所以需要它，是因为只有调用方
    指定标签时，步长才会写入哈希 spec。若案例研究声明了步长，而调用时未指定标签，生成的 spec 身份就会与运行实际注册的
    身份不同。`build_backtest_spec` 会拒绝这种调用，而本函数用于判断是否触发该拒绝条件。
    """
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study / "config" / "setup.yaml"
    try:
        setup = yaml.safe_load(setup_path.read_text())
    except (FileNotFoundError, NotADirectoryError):
        return False
    return bool((setup.get("labels") or {}).get("rebalance_step"))


def declared_rebalance_step(case_study: str, label: str) -> int | None:
    """返回 ``(case_study, label)`` 声明的步长；若未声明则返回 None。

    :func:`get_rebalance_step` 在使用时遇到未声明的标签会抛出异常，这是正确做法：运行时不得推断步长。构造 spec 时需要
    更宽松地询问，因为案例研究未为某标签声明步长并不是错误——它会在每个已安排的时点交易——而且该 spec 必须与步长纳入
    身份之前生成的版本逐字节一致。
    """
    try:
        return get_rebalance_step(case_study, label)
    except (KeyError, FileNotFoundError):
        return None


def thin_to_rebalance_dates(
    predictions: pl.DataFrame,
    cadence: str = "",
    step: int = 1,
    time_col: str = "timestamp",
) -> pl.DataFrame:
    """将预测抽稀到互不重叠的再平衡日期。

    向量化回测分两步抽稀：

    1. **日历对齐** —— 仅保留符合声明再平衡频率的预测时间戳（例如 ``weekly_friday`` 只保留周五，
       ``monthly_month_end`` 只保留月末）。
    2. **非重叠抽稀** —— 每隔 ``step`` 个日历对齐后的日期保留一个，使前向收益窗口不重叠。调用方通过
       :func:`get_rebalance_step` 提供 ``step``；该函数从案例研究 setup.yaml 的 ``labels.rebalance_step`` 中读取。

    参数
    ----------
    predictions : pl.DataFrame
        必须包含 ``time_col``（默认为 ``"timestamp"``）。
    cadence : str
        setup.yaml 中声明的再平衡频率（例如 ``"monthly_month_end"``）。
    step : int
        每笔交易推进的日程时点数（1 = 保留每个日历对齐日期）。必须 >= 1。
    time_col : str
        时间戳列名。

    返回值
    -------
    pl.DataFrame
        经过筛选的 DataFrame，行对应互不重叠的再平衡时点。
    """
    all_dates = predictions[time_col].unique().sort()
    n_dates = len(all_dates)
    if n_dates <= 1:
        return predictions

    # 频率和步长共同确定日程，因此必须成对解析。
    schedule_dates = resolve_decision_schedule(all_dates, cadence, step)

    # 用半连接筛选，避免 Polars is_in 的精度不匹配
    #（group_by().agg(max) 可能改变 Datetime 精度）
    schedule_df = pl.DataFrame({time_col: schedule_dates})
    if schedule_df[time_col].dtype != predictions[time_col].dtype:
        schedule_df = schedule_df.cast({time_col: predictions[time_col].dtype})
    return predictions.join(schedule_df, on=time_col, how="semi")


# ---------------------------------------------------------------------------
# 共享的配置器指标
# ---------------------------------------------------------------------------


def _periods_per_year_from_ann_factor(ann_factor: float) -> int:
    """将年化因子（sqrt(N)）还原为每年周期数。"""
    return max(1, round(ann_factor**2))


def compute_allocator_metrics(
    port_returns: pl.Series | list[float],
    weights_df: pl.DataFrame | None = None,
    ann_factor: float = np.sqrt(252),
    time_col: str = "timestamp",
    cost_rate: float = 0.0,
) -> dict:
    """使用 ml4t-diagnostic 的 PortfolioAnalysis 计算配置器汇总指标。


    参数:
        port_returns: 每周期毛收益的 Series 或列表。若 cost_rate > 0，则在函数内部计算按换手率调整后的净收益。
        weights_df: 可选 DataFrame，含 [timestamp, symbol, weight] 列，用于计算集中度和换手率指标。
        ann_factor: 年化因子（每年周期数的平方根）。
        time_col: weights_df 中的时间列名。
        cost_rate: 应用于换手率的每周期成本率（例如 0.001 表示 10 bps）。若大于 0，则净收益 = 毛收益 - turnover * cost_rate。

    返回值:
        包含 PortfolioAnalysis 收益指标及权重指标（换手率、HHI、有效下注数、最大权重）的字典。
    """
    import numpy as _np
    from ml4t.diagnostic.evaluation import PortfolioAnalysis

    if isinstance(port_returns, pl.Series):
        rets = port_returns.to_numpy()
    else:
        rets = _np.array(port_returns)

    rets = rets[~_np.isnan(rets)]
    _empty_keys = [
        "sharpe",
        "sortino",
        "calmar",
        "omega",
        "total_return",
        "annual_return",
        "max_drawdown",
        "max_dd_duration",
        "var_95",
        "cvar_95",
        "win_rate",
        "profit_factor",
        "stability",
        "avg_turnover",
        "avg_hhi",
        "eff_bets",
        "avg_max_weight",
    ]
    if len(rets) == 0:
        return {k: 0.0 for k in _empty_keys}

    # --- 基于权重的指标（先计算，以便扣除成本）---
    avg_turnover = 0.0
    avg_hhi = 0.0
    eff_bets = 0.0
    avg_max_weight = 0.0
    turnover_per_period = None

    if weights_df is not None and len(weights_df) > 0:
        hhi_ts = (
            weights_df.with_columns(w2=pl.col("weight") ** 2)
            .group_by(time_col)
            .agg(hhi=pl.col("w2").sum(), max_w=pl.col("weight").abs().max())
        )
        avg_hhi = float(hhi_ts["hhi"].mean())
        avg_max_weight = float(hhi_ts["max_w"].mean())
        eff_bets = 1.0 / avg_hhi if avg_hhi > 0 else 0.0

        w_lag = weights_df.sort(time_col, "symbol").with_columns(
            prev_w=pl.col("weight").shift(1).over("symbol").fill_null(0.0)
        )
        to_ts = (
            w_lag.with_columns(delta=(pl.col("weight") - pl.col("prev_w")).abs())
            .group_by(time_col)
            .agg(turnover=pl.col("delta").sum())
        )
        avg_turnover = float(to_ts["turnover"].mean())
        if cost_rate > 0:
            turnover_per_period = to_ts["turnover"].to_numpy()

    # 若提供 cost_rate，则扣除交易成本
    if cost_rate > 0 and turnover_per_period is not None:
        n = min(len(rets), len(turnover_per_period))
        rets = rets[:n] - turnover_per_period[:n] * cost_rate
    elif cost_rate > 0:
        rets = rets - avg_turnover * cost_rate

    # --- 通过 PortfolioAnalysis 计算基于收益的指标 ---
    periods_per_year = _periods_per_year_from_ann_factor(ann_factor)
    pa = PortfolioAnalysis(pl.Series("returns", rets), periods_per_year=periods_per_year)
    stats = pa.compute_summary_stats()
    dd = pa.compute_drawdown_analysis()

    def _safe_round(value: object, digits: int = 4) -> float:
        if isinstance(value, complex):
            value = value.real
        return round(float(value), digits)

    return {
        "sharpe": _safe_round(stats.sharpe_ratio, 4),
        "sortino": _safe_round(stats.sortino_ratio, 4),
        "calmar": _safe_round(stats.calmar_ratio, 4),
        "omega": _safe_round(stats.omega_ratio, 4),
        "total_return": _safe_round(stats.total_return, 6),
        "annual_return": _safe_round(stats.annual_return, 6),
        "max_drawdown": _safe_round(stats.max_drawdown, 6),
        "max_dd_duration": int(dd.max_duration_days),
        "var_95": _safe_round(stats.var_95, 6),
        "cvar_95": _safe_round(stats.cvar_95, 6),
        "win_rate": _safe_round(stats.win_rate, 4),
        "profit_factor": _safe_round(stats.profit_factor, 4),
        "stability": _safe_round(stats.stability, 4),
        "avg_turnover": round(avg_turnover, 6),
        "avg_hhi": round(avg_hhi, 6),
        "eff_bets": round(eff_bets, 2),
        "avg_max_weight": round(avg_max_weight, 6),
    }


def compute_dsr_table(
    returns_by_source: dict[str, pl.Series | np.ndarray],
    periods_per_year: int = 252,
) -> pl.DataFrame:
    """按 Sharpe 对模型变体排序，并对最佳变体进行 raw-K 选择偏差调整。

    用于自定义收益字典的临时 DSR 分析工具。采用 **raw-K** 试验计数（不使用 Marchenko-Pastur 或有效秩校正），
    因此变体相关时会高估试验次数。

    对于摘要或持久化 DSR 数值，优先使用 cohort_metrics 表：

        BacktestExplorer(cs).deflated_sharpe(stage="signal")

    该接口会返回有效秩（ER）DSR（库维护者建议的默认值），并同时提供 MP 和 raw-K 结果供敏感性分析。

    每个变体都有自己的 Sharpe 比率和单独的 PSR（不进行多重检验校正时具备技巧的概率）。最佳变体还会获得 DSR 列，
    展示在测试 K 个策略后，选择偏差会如何降低观察到的 Sharpe。


    参数:
        returns_by_source: 将模型名称映射到收益序列的字典。
        periods_per_year: 年化周期数。

    返回值:
        按 Sharpe 降序排列的 DataFrame，列为：source, sharpe, psr_pvalue, deflated_sharpe, expected_max_sharpe,
        dsr_pvalue, significant, is_best。
    """
    from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

    freq_map = {252: "daily", 52: "weekly", 12: "monthly", 1: "annual"}
    frequency = freq_map.get(periods_per_year, "daily")

    all_returns = []
    names = []
    for name, ret in returns_by_source.items():
        arr = ret.to_numpy() if isinstance(ret, pl.Series) else np.asarray(ret)
        all_returns.append(arr)
        names.append(name)

    if not all_returns:
        return pl.DataFrame(
            schema={
                "source": pl.Utf8,
                "sharpe": pl.Float64,
                "psr_pvalue": pl.Float64,
                "deflated_sharpe": pl.Float64,
                "expected_max_sharpe": pl.Float64,
                "dsr_pvalue": pl.Float64,
                "significant": pl.Boolean,
                "is_best": pl.Boolean,
            }
        )

    # 逐变体 PSR（单独的技巧概率，不进行多重检验校正）
    per_variant_psr = {}
    sharpes = {}
    for i, name in enumerate(names):
        arr = all_returns[i]
        sr = float(np.mean(arr) / max(np.std(arr, ddof=1), 1e-8) * np.sqrt(periods_per_year))
        sharpes[name] = sr
        try:
            psr = deflated_sharpe_ratio(
                [arr], frequency=frequency, periods_per_year=periods_per_year
            )
            per_variant_psr[name] = psr
        except Exception as exc:
            warnings.warn(f"DSR computation failed for {name}: {exc}", stacklevel=2)
            per_variant_psr[name] = None

    # 汇总所有变体的 DSR（对 K 个变体中最佳结果进行选择偏差调整）
    # 过滤方差为零的收益序列（例如测试数据中的常数收益或全零收益）
    valid_returns = [r for r in all_returns if np.std(r, ddof=1) > 1e-10]
    if not valid_returns:
        return pl.DataFrame(
            schema={
                "source": pl.Utf8,
                "sharpe": pl.Float64,
                "psr_pvalue": pl.Float64,
                "deflated_sharpe": pl.Float64,
                "expected_max_sharpe": pl.Float64,
                "dsr_pvalue": pl.Float64,
                "significant": pl.Boolean,
                "is_best": pl.Boolean,
            }
        )
    dsr = deflated_sharpe_ratio(
        valid_returns, frequency=frequency, periods_per_year=periods_per_year
    )

    # 按 Sharpe 识别最佳变体
    best_name = max(sharpes, key=sharpes.get)

    rows = []
    for name in names:
        psr = per_variant_psr.get(name)
        is_best = name == best_name
        rows.append(
            {
                "source": name,
                "sharpe": round(sharpes[name], 4),
                "psr_pvalue": round(psr.p_value, 4) if psr else None,
                "deflated_sharpe": round(dsr.deflated_sharpe, 4) if is_best else None,
                "expected_max_sharpe": round(dsr.expected_max_sharpe, 4) if is_best else None,
                "dsr_pvalue": round(dsr.p_value, 4) if is_best else None,
                "significant": bool(dsr.is_significant) if is_best else None,
                "is_best": is_best,
            }
        )

    # 按 Sharpe 降序排序，使最佳变体位于第 0 行
    df = pl.DataFrame(rows).sort("sharpe", descending=True)
    return df


def print_stage_dsr_summary(
    explorer,
    *,
    stages: tuple[str, ...] = ("signal", "allocation", "cost_sensitivity", "risk_overlay"),
    top_n: int = 20,
    head: int = 10,
    prediction_hashes: tuple[str, ...] | list[str] | None = None,
) -> None:
    """打印案例研究 explorer 各阶段的 DSR / PSR 表。

    选择偏差问题——“尝试 K 个变体后，领先者是否具备技巧？”——在流水线的每个阶段都有明确定义，而不只适用于
    等权基线。此辅助函数遍历四个阶段，为每个阶段打印领先者表（列出各变体的 PSR 和领先者的 DSR），并静默跳过
    没有数据的阶段。
    """
    for stage in stages:
        display_stage = "equal-weight baseline" if stage == "signal" else stage
        try:
            table = explorer.deflated_sharpe(
                stage=stage, top_n=top_n, prediction_hashes=prediction_hashes
            )
        except ValueError as exc:
            if "zero variance" in str(exc).lower():
                print(f"\n--- DSR @ {display_stage}: skipped ({exc}) ---")
                continue
            raise
        except Exception as exc:  # pragma: no cover
            print(f"\n--- DSR @ {display_stage}: error ({exc}) ---")
            continue
        if table is None or table.is_empty():
            continue
        print(f"\n--- DSR @ {display_stage} (K={table.height}) ---")
        print(table.head(head))


def infer_session_alignment(calendar: str | None) -> bool:
    """推断收益是否应按交易时段对齐。"""
    return bool(calendar and "CME" in str(calendar).upper())


def _extract_session_aligned_returns(result: BacktestResult) -> pl.DataFrame:
    """当 ml4t-backtest 的辅助函数遇到 dtype 问题时，重新构建按交易时段对齐的收益。"""
    from zoneinfo import ZoneInfo

    from ml4t.backtest.sessions import SessionConfig, assign_session_date

    equity_df = (
        result.to_equity_dataframe()
        .select("timestamp", "equity")
        .with_columns(pl.col("equity").cast(pl.Float64))
    )
    if equity_df.is_empty():
        return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})

    session_config = SessionConfig(
        calendar=result.config.calendar,
        timezone=result.config.timezone,
        session_start_time=getattr(result.config, "session_start_time", None),
    )
    tz = ZoneInfo(session_config.timezone)
    session_start_hour = session_config.get_session_start_hour()
    session_start_minute = session_config.get_session_start_minute()
    timestamps = equity_df["timestamp"].to_list()
    session_dates = [
        assign_session_date(ts, tz, session_start_hour, session_start_minute) for ts in timestamps
    ]

    daily = (
        pl.DataFrame(
            {
                "timestamp": timestamps,
                "equity": equity_df["equity"].to_list(),
                "session_date": session_dates,
            },
            strict=False,
        )
        .group_by("session_date")
        .agg(
            pl.col("equity").first().alias("open_equity"),
            pl.col("equity").last().alias("close_equity"),
        )
        .sort("session_date")
    )

    prev_close = daily.select(pl.col("close_equity").shift(1)).to_series()
    return (
        daily.with_columns(
            ((pl.col("close_equity") - prev_close) / prev_close)
            .fill_null(0.0)
            .alias("daily_return")
        )
        .select(pl.col("session_date").cast(pl.Date).alias("timestamp"), "daily_return")
        .sort("timestamp")
        .unique("timestamp", keep="last")
    )


def extract_daily_returns_frame(
    result: BacktestResult,
    calendar: str | None = None,
    session_aligned: bool | None = None,
) -> pl.DataFrame:
    """从 BacktestResult 提取带日期的日收益。

    优先使用 `to_daily_pnl()`，使输出包含 date/session_date 标签。
    """
    if session_aligned is None:
        cal = calendar
        if cal is None and hasattr(result, "config") and result.config is not None:
            cal = getattr(result.config, "calendar", None)
        session_aligned = infer_session_alignment(cal)

    if hasattr(result, "to_daily_pnl"):
        try:
            daily = result.to_daily_pnl(session_aligned=session_aligned)
        except TypeError:
            if session_aligned and getattr(result, "config", None) is not None:
                return _extract_session_aligned_returns(result)
            daily = None
        if daily is not None:
            if daily.is_empty():
                return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})
            date_col = "session_date" if "session_date" in daily.columns else "date"
            if date_col not in daily.columns:
                msg = f"to_daily_pnl() missing date column. Columns: {daily.columns}"
                raise ValueError(msg)
            return (
                daily.select(
                    pl.col(date_col).cast(pl.Date).alias("timestamp"),
                    pl.col("return_pct").cast(pl.Float64).alias("daily_return"),
                )
                .sort("timestamp")
                .unique("timestamp", keep="last")
            )

    if hasattr(result, "to_daily_returns"):
        daily_returns = result.to_daily_returns(
            calendar=calendar,
            session_aligned=session_aligned,
        )
        if not isinstance(daily_returns, pl.Series):
            daily_returns = pl.Series("daily_return", np.asarray(daily_returns, dtype=float))
        return pl.DataFrame(
            {"date_idx": np.arange(len(daily_returns)), "daily_return": daily_returns}
        )

    if hasattr(result, "to_returns_series"):
        rets = result.to_returns_series()
        if not isinstance(rets, pl.Series):
            rets = pl.Series("daily_return", np.asarray(rets, dtype=float))
        return pl.DataFrame({"date_idx": np.arange(len(rets)), "daily_return": rets})

    msg = "BacktestResult has no daily or period returns export method"
    raise AttributeError(msg)


def aggregate_timestamped_returns_to_daily(
    returns_df: pl.DataFrame,
    *,
    timestamp_col: str = "timestamp",
    return_col: str = "ret",
    calendar: str | None = None,
    session_aligned: bool | None = None,
) -> pl.DataFrame:
    """将带时间戳的周期收益汇总为日收益。

    对 CME 式交易时段，如果可用，则按交易时段日期归属。
    """
    if returns_df.is_empty():
        return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})

    if timestamp_col not in returns_df.columns or return_col not in returns_df.columns:
        msg = f"Expected columns '{timestamp_col}' and '{return_col}'. Got: {returns_df.columns}"
        raise ValueError(msg)

    out = returns_df.select([timestamp_col, return_col]).drop_nulls()
    if out.is_empty():
        return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})

    if out[timestamp_col].dtype == pl.Utf8:
        out = out.with_columns(pl.col(timestamp_col).str.to_datetime(strict=False))

    if session_aligned is None:
        session_aligned = infer_session_alignment(calendar)

    if session_aligned:
        try:
            from zoneinfo import ZoneInfo

            from ml4t.backtest.sessions import SessionConfig, assign_session_date

            cfg = SessionConfig(calendar=str(calendar or "CME_Equity"))
            tz = ZoneInfo(cfg.timezone)
            sh = cfg.get_session_start_hour()
            sm = cfg.get_session_start_minute()
            ts = out[timestamp_col].to_list()
            session_dates = [assign_session_date(t, tz, sh, sm).date() for t in ts]
            out = out.with_columns(pl.Series("timestamp", session_dates, dtype=pl.Date))
        except Exception:
            out = out.with_columns(pl.col(timestamp_col).dt.date().alias("timestamp"))
    else:
        out = out.with_columns(pl.col(timestamp_col).dt.date().alias("timestamp"))

    return (
        out.group_by("timestamp")
        .agg(daily_return=((1.0 + pl.col(return_col)).product() - 1.0))
        .sort("timestamp")
    )


# ---------------------------------------------------------------------------
# 配置提取
# ---------------------------------------------------------------------------


def get_backtest_config(case_study_id: str) -> BacktestConfig:
    """从 setup.yaml 提取回测配置。

    将异构的 costs 配置统一规范化为 (commission_bps, slippage_bps) 二元组。


    参数:
        case_study_id: 案例研究标识符

    返回值:
        成本和执行参数已规范化的 BacktestConfig
    """
    case_dir = get_case_study_dir(case_study_id)
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    market_semantics = resolve_market_semantics(case_study_id, setup)

    labels = setup["labels"]
    evaluation = setup["evaluation"]
    decision = setup.get("decision", {})
    mapping = setup.get("mapping", {})
    costs = setup.get("costs", {})

    # 将成本规范化为 (commission_bps, slippage_bps)
    commission_bps, slippage_bps = _normalize_costs(costs, case_study_id)

    # 根据 mapping 状态空间标记判断是否为多空。
    # 单边做空状态（例如 short_straddle_hedged）不应触发横截面多空组合构造。
    position_space = str(mapping.get("position_state_space", "long_only")).strip().lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", position_space) if tok]
    long_short = "long" in tokens and "short" in tokens

    # 确定频率的优先级：entry_cadence > cadence > bar_frequency > default
    cadence = (
        decision.get("entry_cadence")
        or decision.get("cadence")
        or decision.get("bar_frequency")
        or "monthly_month_end"
    )

    backtest_block = setup.get("backtest", {}) or {}
    rebalance_block = backtest_block.get("rebalance", {}) or {}
    default_rebal = rebalance_block.get("default", {}) or {}

    # 引擎级执行默认值的唯一事实来源。笔记本不得自行声明 INITIAL_CASH / SHARE_TYPE 常量。迁移期间暂时
    # 回退到此前的笔记本默认值；案例研究的 setup.yaml 应显式声明 ``execution:`` 区块。
    execution = setup.get("execution", {}) or {}
    initial_cash = float(execution.get("initial_cash", 100_000.0))
    share_type = str(execution.get("share_type", "integer"))

    # 按标签覆盖。`entry_cadence_by_label` 遵循上面的 `entry_cadence > cadence` 优先级；两个字段都未配置该标签时，
    # 按案例研究默认频率交易。
    cadence_by_label = {
        str(k): str(v)
        for k, v in (
            decision.get("entry_cadence_by_label") or decision.get("cadence_by_label") or {}
        ).items()
    }
    _declared = set(labels.get("variants") or []) | {labels["primary"]}
    _unknown = sorted(set(cadence_by_label) - _declared)
    if _unknown:
        raise ValueError(
            f"decision.cadence_by_label names {_unknown} which are not declared in labels "
            f"for {case_study_id}; known labels: {sorted(_declared)}"
        )

    return BacktestConfig(
        case_study_id=case_study_id,
        primary_label=labels["primary"],
        label_buffer=labels.get("buffer", ""),
        calendar=market_semantics.get("calendar") or evaluation.get("calendar", "NYSE"),
        cadence=cadence,
        execution_delay=decision.get("execution_delay", "next_bar_open"),
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        costs_class=costs.get("class", "material"),
        long_short=long_short,
        holdout_start=evaluation.get("holdout_start", ""),
        holdout_end=evaluation.get("holdout_end", ""),
        n_splits=evaluation.get("n_splits", 1),
        raw_costs=costs,
        min_weight_change=float(default_rebal.get("min_weight_change", 0.005)),
        min_trade_value=float(default_rebal.get("min_trade_value", 100.0)),
        initial_cash=initial_cash,
        share_type=share_type,
        cadence_by_label=cadence_by_label,
    )


def get_benchmark_rebalance_thresholds(case_study_id: str) -> tuple[float, float]:
    """返回基准配置的 (min_weight_change, min_trade_value)。

    从 setup.yaml:backtest.rebalance.benchmark 读取。基准策略是全资产池等权组合，需要禁用阈值（对于合理规模的资产池，
    单资产权重 = 1/N 都低于默认值 0.5%），因此此配置通常返回 (0.0, 0.0)。若未声明 benchmark 区块，则回退到默认配置。
    """
    case_dir = get_case_study_dir(case_study_id)
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    rebal = (setup.get("backtest", {}) or {}).get("rebalance", {}) or {}
    bench = rebal.get("benchmark") or rebal.get("default") or {}
    return (
        float(bench.get("min_weight_change", 0.0)),
        float(bench.get("min_trade_value", 0.0)),
    )


def _normalize_costs(costs: dict, case_study_id: str) -> tuple[float, float]:
    """将异构成本结构转换为 (commission_bps, slippage_bps)。

    返回值:
        (commission_bps, slippage_bps)，单位均为基点。
    """
    if not costs or costs.get("class") == "negligible":
        return 0.0, 0.0

    # 大多数案例研究：per_leg_cost_bps_range → 区间中点
    if "per_leg_cost_bps_range" in costs:
        lo, hi = costs["per_leg_cost_bps_range"]
        midpoint = (lo + hi) / 2
        # 将佣金和滑点大致按 60/40 分配
        return midpoint * 0.6, midpoint * 0.4

    # 加密资产：fee_schedule 中的 taker/maker 费率
    if "fee_schedule" in costs:
        fee = costs["fee_schedule"]
        taker = fee.get("taker_bps", 4)
        maker = fee.get("maker_bps", 2)
        # 采用 taker 作为保守估计（大多数散户交易会使用 taker）
        return float(taker), 1.0  # 流动性较好的加密资产仅计入极低滑点

    # 往返成本
    if "round_trip_cost_bps" in costs:
        rt = costs["round_trip_cost_bps"]
        per_leg = rt / 2
        return per_leg * 0.6, per_leg * 0.4

    # 回退处理：涵盖 cme_futures（commission_per_contract + spread_ticks）
    # 和其他非标准成本结构。对 CME 期货，精确换算为 bps 需要合约特定名义金额；在 30 个产品的资产池中，
    # 总计 7 bps 是合理的汇总估计。
    return 5.0, 2.0
