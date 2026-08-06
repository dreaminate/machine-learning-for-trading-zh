"""第 16–19 章回测案例 notebooks 的通用加载器。

替代已过时的 16_strategy_simulation/code/prediction_loader.py，
负责统一 9 个案例研究和 5 个模型族的 schema。

主要函数：
    load_backtest_predictions(): 加载并标准化预测产物
    load_backtest_prices(): 加载并标准化供 DataFeed 使用的价格数据
    build_target_weights(): 将预测转为组合权重，委托 utils.signals 实现
    get_backtest_config(): 从 setup.yaml 提取成本、日历和再平衡配置
    compute_allocator_metrics(): 一次计算 11 项 allocator 汇总指标
    compute_dsr_table(): 计算全部模型变体的 DSR，并计入选择偏差
    extract_daily_returns_frame(): 从 BacktestResult 提取日收益率
    aggregate_timestamped_returns_to_daily(): 将带时间戳的收益率聚合为日频
    infer_session_alignment(): 判断收益率是否需要按交易时段对齐

用法：
    from case_studies.utils.backtest_loaders import (
        load_backtest_predictions,
        load_backtest_prices,
        build_target_weights,
        get_backtest_config,
        compute_allocator_metrics,
        compute_dsr_table,
    )
"""

from __future__ import annotations

import re
import sqlite3
import warnings
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import yaml

from case_studies.utils.notebook_contracts import degenerate_prediction_sql
from case_studies.utils.registry import model_source
from case_studies.utils.signals import build_target_weights
from utils.artifact_specs import resolve_market_runtime, resolve_market_semantics
from utils.paths import get_case_study_dir

if TYPE_CHECKING:
    from ml4t.backtest.result import BacktestResult

# ---------------------------------------------------------------------------
# 常量。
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

# 预测数据中可能作为实体标识的列。
_ENTITY_COLS = {"symbol", "product", "stock_id", "entity", "instrument_id", "asset"}

# 预测数据中可能作为时间标识的列。
_TIME_COLS = {"date", "timestamp", "session_date"}

# 预测数据标准化后的输出 schema。
_PRED_SCHEMA = ["timestamp", "symbol", "y_score", "y_true", "fold_id", "model_id", "source"]

# 使用 vectorized（非 Engine）回测的案例研究。
VECTORIZED_CASE_STUDIES = {"us_firm_characteristics", "sp500_options"}


@cache
def _load_backtest_preset_config(case_study_id: str) -> dict:
    """如果存在，则加载案例研究的回测 preset。"""
    case_dir = get_case_study_dir(case_study_id)
    path = case_dir / "config" / "backtest" / "base.yaml"
    if not path.exists():
        return {}
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _preset_requests_quotes(case_study_id: str) -> bool:
    """回测 preset 需要 bid/ask 列时返回 True。"""
    preset = _load_backtest_preset_config(case_study_id)
    feed = preset.get("feed", {})
    execution = preset.get("execution", {})
    return bool(feed.get("bid_col") or feed.get("ask_col")) or (
        execution.get("execution_price") in {"bid", "ask", "quote_mid", "quote_side"}
        or execution.get("mark_price") in {"bid", "ask", "quote_mid", "quote_side"}
    )


# ---------------------------------------------------------------------------
# 数据类。
# ---------------------------------------------------------------------------


@dataclass
class BacktestPredictions:
    """标准化预测数据容器。"""

    predictions: pl.DataFrame  # 列为 [timestamp, symbol, y_score, y_true, fold_id, model_id, source]。
    case_study_id: str
    label: str
    model_families: list[str]
    n_assets: int
    n_timestamps: int
    date_range: tuple[str, str]
    sources: dict[str, int] = field(default_factory=dict)  # 格式为 {family: n_rows}。
    registry_entries: list[dict] = field(default_factory=list)


@dataclass
class BacktestConfig:
    """从 setup.yaml 提取的回测配置。"""

    case_study_id: str
    primary_label: str
    label_buffer: str
    calendar: str
    cadence: str
    execution_delay: str
    commission_bps: float  # 标准化单值，取区间中点。
    slippage_bps: float  # 估计滑点。
    costs_class: str  # 取值为 "material" 或 "negligible"。
    long_short: bool
    holdout_start: str
    holdout_end: str
    n_splits: int
    raw_costs: dict  # setup.yaml 中原始 costs 部分。
    min_weight_change: float = 0.005  # Engine 再平衡阈值，低于该值时跳过。
    min_trade_value: float = 100.0  # Engine 再平衡阈值，交易金额低于该值时跳过。
    initial_cash: float = 100_000.0  # SSOT，来自 setup.yaml::execution.initial_cash。
    share_type: str = "integer"  # SSOT，来自 setup.yaml::execution.share_type。


def load_contract_specs_from_yaml(yaml_path: Path | None = None):
    """从 YAML 加载期货合约规格，并根据 tick value 推导合约乘数。"""
    from ml4t.backtest import AssetClass, ContractSpec

    if yaml_path is None:
        repo_root = Path(__file__).resolve().parents[2]  # case_studies/utils/ 的上两级是仓库根目录。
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


# ---------------------------------------------------------------------------
# 加载预测数据。
# ---------------------------------------------------------------------------


def _detect_entity_col(df: pl.DataFrame) -> str | None:
    """识别 DataFrame 中的实体列。"""
    for col in _ENTITY_COLS:
        if col in df.columns:
            return col
    return None


def _detect_time_col(df: pl.DataFrame) -> str | None:
    """识别 DataFrame 中的时间列。"""
    for col in _TIME_COLS:
        if col in df.columns:
            return col
    return None


def _normalize_predictions(
    df: pl.DataFrame,
    source: str,
    case_study_id: str,
) -> pl.DataFrame:
    """将预测 DataFrame 标准化为 canonical schema。

    支持两类预测 schema：
    - Linear：[date/timestamp, entity, fold, model, prediction, actual]
    - GBM/DL/Latent：[date/timestamp, entity, y_true, y_score, fold_id, model_id]

    返回：[timestamp, symbol, y_score, y_true, fold_id, model_id, source]
    """
    time_col = _detect_time_col(df)
    entity_col = _detect_entity_col(df)

    if time_col is None:
        msg = f"No time column found in {source} predictions for {case_study_id}. Columns: {df.columns}"
        raise ValueError(msg)

    # 将列重命名为 canonical 名称。
    renames = {}

    # 时间列统一为 timestamp。
    if time_col != "timestamp":
        renames[time_col] = "timestamp"

    # 实体列统一为 symbol。
    if entity_col and entity_col != "symbol" and "symbol" not in df.columns:
        renames[entity_col] = "symbol"

    # Linear schema：prediction→y_score、actual→y_true、fold→fold_id、model→model_id。
    if "prediction" in df.columns:
        renames["prediction"] = "y_score"
        renames["actual"] = "y_true"
        renames["fold"] = "fold_id"
        renames["model"] = "model_id"
    elif "model_id" not in df.columns and "config" in df.columns:
        renames["config"] = "model_id"

    if renames:
        df = df.rename(renames)

    if case_study_id == "cme_futures" and "position" in df.columns:
        df = df.filter(pl.col("position") == 0)

    # 类型标准化。

    # 将日期类型转为 Datetime，保证 timestamp 列一致。
    ts_dtype = df.schema["timestamp"]
    if ts_dtype == pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    elif ts_dtype == pl.String or ts_dtype == pl.Utf8:
        # 字符串时间戳，例如 latent_factors PCA，解析为 Datetime。
        df = df.with_columns(pl.col("timestamp").str.to_datetime().cast(pl.Datetime("us")))
    elif hasattr(ts_dtype, "time_zone") and ts_dtype.time_zone:
        # 删除时区信息；crypto 数据使用 UTC。
        df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

    # 保证 fold_id 为 Int64。
    if "fold_id" in df.columns and df.schema["fold_id"] != pl.Int64:
        df = df.with_columns(pl.col("fold_id").cast(pl.Int64))

    # 保证 model_id 为 String。
    if "model_id" in df.columns and df.schema["model_id"] != pl.String:
        df = df.with_columns(pl.col("model_id").cast(pl.String))

    # 保证 symbol 为 String；us_firm 的 stock_id 原为 UInt32。
    if "symbol" in df.columns and df.schema["symbol"] != pl.String:
        df = df.with_columns(pl.col("symbol").cast(pl.String))

    # 增加 source 列。
    df = df.with_columns(pl.lit(source).alias("source"))

    # 只保留 canonical 列，删除 position、重复 instrument_id 等额外列。
    keep = [c for c in _PRED_SCHEMA if c in df.columns]
    return df.select(keep)


def _load_registry_prediction_frames(
    case_study_id: str,
    case_dir: Path,
    label: str,
    model_families: list[str],
    split: str,
    best_only: bool,
) -> tuple[list[pl.DataFrame], dict[str, int], list[dict]]:
    # 使用 run_log/registry.db 中的新 registry；registry 重构后它是 SSOT。
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return [], {}, []

    requested = set(model_families)

    # 连接查询 prediction_sets 与 training_runs，按 label 和 split 筛选。
    conn = sqlite3.connect(str(db_path))
    try:
        query = """
            SELECT
                p.prediction_hash,
                p.training_hash,
                p.split,
                t.family,
                t.config_name,
                t.label,
                t.created_at
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE t.label = ?
        """
        # 删除包含任一常数预测（NULL-IC）fold 的预测集，避免回测退化的 L1/EN 模型。
        # 详见 degenerate_prediction_sql()。
        query += degenerate_prediction_sql("p.prediction_hash")
        params: list[str] = [label]

        if split == "validation":
            query += " AND p.split = 'validation'"
        elif split == "holdout":
            query += " AND p.split = 'holdout'"
        # split == "all" 时不增加额外过滤条件。

        rows = conn.execute(query, params).fetchall()
        col_names = [
            "prediction_hash",
            "training_hash",
            "split",
            "family",
            "config_name",
            "label",
            "created_at",
        ]
    finally:
        conn.close()

    frames: list[pl.DataFrame] = []
    sources: dict[str, int] = {}
    entries: list[dict] = []

    for row_tuple in rows:
        row = dict(zip(col_names, row_tuple, strict=False))
        family = str(row.get("family", "")).strip()
        if family not in requested:
            continue

        prediction_hash = row["prediction_hash"]
        pred_path = case_dir / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
        if not pred_path.exists():
            continue

        try:
            raw = pl.read_parquet(pred_path)
        except Exception as exc:
            warnings.warn(f"Failed to read predictions {pred_path}: {exc}", stacklevel=2)
            continue
        if raw.is_empty():
            continue

        source = model_source(family, row.get("config_name"))
        run_split = row.get("split", "validation")
        if split == "all" and run_split == "holdout":
            source = f"{source}/holdout"
        normalized = _normalize_predictions(raw, source, case_study_id)

        if best_only and family != "latent_factors":
            normalized = _select_best_predictions(normalized)

        frames.append(normalized)
        source_counts = normalized.group_by("source").agg(n=pl.len())
        for count_row in source_counts.iter_rows(named=True):
            source_name = count_row["source"]
            sources[source_name] = sources.get(source_name, 0) + count_row["n"]

        entries.append(
            {
                "hash": prediction_hash,
                "family": family,
                "label": row.get("label"),
                "created_at": row.get("created_at"),
                "source": source,
                "predictions_path": str(pred_path),
            }
        )

    return frames, sources, entries


def _load_cme_front_month_targets(case_dir: Path, label: str) -> pl.DataFrame | None:
    label_path = case_dir / "labels" / f"{label}.parquet"
    if not label_path.exists():
        return None
    try:
        labels = pl.read_parquet(label_path)
    except Exception as exc:
        warnings.warn(f"Failed to read labels {label_path}: {exc}", stacklevel=2)
        return None
    if label not in labels.columns or "position" not in labels.columns:
        return None
    time_col = (
        "timestamp"
        if "timestamp" in labels.columns
        else "date"
        if "date" in labels.columns
        else None
    )
    asset_col = (
        "product"
        if "product" in labels.columns
        else "symbol"
        if "symbol" in labels.columns
        else None
    )
    if time_col is None or asset_col is None:
        return None
    return (
        labels.filter(pl.col("position") == 0)
        .select(
            [
                pl.col(time_col).cast(pl.Datetime("us")).alias("timestamp"),
                pl.col(asset_col).cast(pl.String).alias("symbol"),
                pl.col(label).cast(pl.Float64).alias("_front_y_true"),
            ]
        )
        .unique(subset=["timestamp", "symbol"], keep="first")
    )


def _select_best_predictions(df: pl.DataFrame) -> pl.DataFrame:
    """从多模型预测文件中选择各 fold 的最佳模型。

    当文件包含多个模型时，例如 linear 有 9 个以上模型、GBM 有多套配置，
    选择各 fold 中 y_score 与 y_true 平均绝对相关性最高的模型。
    """
    if "model_id" not in df.columns:
        return df

    n_models = df["model_id"].n_unique()
    if n_models <= 1:
        return df

    # 在全部 folds 上计算各模型的秩 IC。
    model_ics = (
        df.group_by("model_id")
        .agg(
            ic=pl.corr("y_score", "y_true", method="spearman"),
            n_obs=pl.len(),
        )
        .sort("ic", descending=True)
    )

    best_model = model_ics.row(0, named=True)["model_id"]
    return df.filter(pl.col("model_id") == best_model)


def load_backtest_predictions(
    case_study_id: str,
    label: str | None = None,
    model_families: list[str] | None = None,
    best_only: bool = True,
    split: str = "validation",
    use_registry: bool | None = None,  # 已弃用；registry 始终是主要来源。
) -> BacktestPredictions:
    """加载并标准化回测所需的预测产物。

    模型 registry（``registry.db`` / ``models.db``）是权威来源。预测数据从内容寻址的
    运行目录（``run_log/models/runs/{hash}/`` 或 ``models/runs/{hash}/``）加载，
    并由 registry 的 ``model_runs`` 表索引。

    参数：
        case_study_id：案例研究标识，例如 "etfs"、"cme_futures"。
        label：目标标签，例如 "fwd_ret_21d"。None 表示使用 setup.yaml 中的主要标签。
        model_families：待加载模型族列表。None 表示全部可用模型族。
        best_only：True 表示每个模型族只选择最佳模型；False 表示返回全部模型。
        split：待加载预测 split，可选 "validation"、"holdout" 或 "all"。
        use_registry：已弃用并忽略；始终使用 registry。

    返回：
        BacktestPredictions，其中包含标准化的 [timestamp, symbol, y_score, y_true,
        fold_id, model_id, source] DataFrame。
    """
    case_dir = get_case_study_dir(case_study_id)

    # 未传入 label 时，从 setup.yaml 解析。
    if label is None:
        setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
        label = setup["labels"]["primary"]

    if model_families is None:
        model_families = MODEL_FAMILIES

    valid_splits = {"validation", "holdout", "all"}
    if split not in valid_splits:
        msg = f"Invalid split='{split}'. Must be one of {sorted(valid_splits)}"
        raise ValueError(msg)

    cme_front_targets = (
        _load_cme_front_month_targets(case_dir, label) if case_study_id == "cme_futures" else None
    )

    # 主要来源：由 registry 支撑的内容寻址运行产物。
    frames, sources, registry_entries = _load_registry_prediction_frames(
        case_study_id=case_study_id,
        case_dir=case_dir,
        label=label,
        model_families=model_families,
        split=split,
        best_only=best_only,
    )

    if not frames:
        msg = f"No predictions found for {case_study_id}/{label} in families {model_families}"
        raise FileNotFoundError(msg)

    predictions = pl.concat(frames, how="diagonal_relaxed")
    if case_study_id == "cme_futures":
        if (
            cme_front_targets is not None
            and "timestamp" in predictions.columns
            and cme_front_targets.schema.get("timestamp") != predictions.schema.get("timestamp")
        ):
            cme_front_targets = cme_front_targets.with_columns(
                pl.col("timestamp").cast(predictions.schema["timestamp"])
            )
        base_sort = ["timestamp", "symbol", "source"]
        fold_sort = ["fold_id"] if "fold_id" in predictions.columns else []
        fold_desc = [True] if fold_sort else []
        if cme_front_targets is not None and {"timestamp", "symbol", "y_true"}.issubset(
            predictions.columns
        ):
            predictions = predictions.join(
                cme_front_targets, on=["timestamp", "symbol"], how="left"
            )
            predictions = predictions.with_columns(
                (pl.col("y_true") - pl.col("_front_y_true")).abs().alias("_front_err")
            )
            predictions = predictions.sort(
                by=base_sort + ["_front_err"] + fold_sort,
                descending=[False, False, False, False] + fold_desc,
                nulls_last=True,
            )
            predictions = predictions.unique(subset=["timestamp", "symbol", "source"], keep="first")
            predictions = predictions.drop(["_front_y_true", "_front_err"])
        else:
            predictions = predictions.sort(
                by=base_sort + fold_sort,
                descending=[False, False, False] + fold_desc,
                nulls_last=True,
            ).unique(subset=["timestamp", "symbol", "source"], keep="first")
        predictions = predictions.sort(["source", "timestamp", "symbol"])
        sources = {
            row["source"]: row["n"]
            for row in predictions.group_by("source").agg(pl.len().alias("n")).iter_rows(named=True)
        }

    # 计算汇总统计。
    n_assets = predictions["symbol"].n_unique() if "symbol" in predictions.columns else 0
    ts_col = "timestamp"
    n_timestamps = predictions[ts_col].n_unique()
    date_range = (
        str(predictions[ts_col].min()),
        str(predictions[ts_col].max()),
    )

    return BacktestPredictions(
        predictions=predictions,
        case_study_id=case_study_id,
        label=label,
        model_families=[f for f in model_families if any(s.startswith(f) for s in sources)],
        n_assets=n_assets,
        n_timestamps=n_timestamps,
        date_range=date_range,
        sources=sources,
        registry_entries=registry_entries,
    )


# ---------------------------------------------------------------------------
# 加载价格数据。
# ---------------------------------------------------------------------------

# 各案例研究的价格标准化配置。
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
        "close_col": None,  # 无 OHLCV；十等分组合使用 ret 列。
        "ohlcv": False,
        # 无 loader；使用已物化的 prices.parquet，仅含收益率，没有 OHLCV 来源。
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
        "close_col": "close",
        "ohlcv": True,
        "loader": "cme_futures",
        "drop_cols": ["bar_count", "session_start", "session_end"],
        "filter": {"tenor": 0},  # 只保留近月合约。
    },
    "sp500_options": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "underlying_price",  # 不使用标准 OHLCV。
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
        # 重命名 adj_ 列之前删除原始 OHLCV，避免产生重复列。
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


def _load_via_canonical(
    loader_name: str,
    max_symbols: int = 0,
    frequency: str = "",
    include_quotes: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """分派至 canonical 数据加载器，不直接读取 prices.parquet。"""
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

        freq = frequency or "15m"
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
    """加载并标准化供 DataFeed 使用的价格数据。

    标准案例返回列为 [timestamp, symbol, open, high, low, close, volume] 的
    DataFrame；特殊案例返回各自专用列，例如 us_firm 使用 ret，sp500_options
    使用 instrument-level 数据。

    参数：
        case_study_id：案例研究标识。
        max_symbols：限制投资范围大小，0 表示全部标的。
        frequency：覆盖由 loader 支撑案例的 bar 频率，例如 "1m"、"15m"、"1h"；
            空字符串表示使用案例默认值。
        include_quotes：True 时包含 bid/ask OHLCV 列，仅适用于 loader 支撑的案例。
            用于风险层止损监控和能够感知 bid/ask 的执行。
        start_date：可选下界（``YYYY-MM-DD``），下推到 parquet 读取以裁剪 row group。
            调用方应传入 canonical ``(cs, label, split)`` 窗口，使内存占用随窗口而不是
            完整历史扩张。``load_backtest_prices_for`` 可通过 ``canonical_window``
            自动解析该窗口。
        end_date：可选上界（``YYYY-MM-DD``），同样下推到 parquet 读取。

    返回：
        已标准化、可直接交给 DataFeed 的价格 DataFrame。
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

    # 分派至 canonical loader，使多数案例无需读取已物化的 prices.parquet。
    if loader_name:
        df = _load_via_canonical(
            loader_name,
            max_symbols,
            effective_frequency,
            effective_include_quotes,
            start_date=start_date,
            end_date=end_date,
        )
        # 应用加载后过滤，例如 CME 近月合约的 tenor=0。
        if "filter" in config:
            for col, val in config["filter"].items():
                df = df.filter(pl.col(col) == val)
    else:
        # 文件型回退路径：US Firms 只含收益率，SP500 Options 使用 straddles。
        # 延迟应用日期过滤，使 parquet row-group pruning 生效。
        case_dir = get_case_study_dir(case_study_id)
        prices_file = config.get("prices_file", "prices.parquet")
        prices_path = case_dir / "labels" / prices_file
        lf = pl.scan_parquet(prices_path)
        if "filter" in config:
            for col, val in config["filter"].items():
                lf = lf.filter(pl.col(col) == val)
        # 下推日期条件，并根据 dtype 选择比较方式。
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

    # 删除不需要的列。
    drop = [c for c in config.get("drop_cols", []) if c in df.columns]
    if drop:
        df = df.drop(drop)

    # 应用重命名，例如 us_equities 的 adj_ 列。
    if "rename_cols" in config:
        renames = {k: v for k, v in config["rename_cols"].items() if k in df.columns}
        if renames:
            df = df.rename(renames)

    # 非标准收盘价列统一重命名为 close。
    close_col = config.get("close_col")
    if close_col and close_col != "close" and close_col in df.columns:
        df = df.rename({close_col: "close"})

    # 实体列统一重命名为 symbol。
    entity_col = config["entity_col"]
    if entity_col not in df.columns:
        detected_entity = _detect_entity_col(df)
        if detected_entity is None:
            msg = f"No entity column found for {case_study_id}. Columns: {df.columns}"
            raise KeyError(msg)
        entity_col = detected_entity
    if entity_col != "symbol" and entity_col in df.columns:
        df = df.rename({entity_col: "symbol"})

    # 保证 symbol 为 String。
    if "symbol" in df.columns and df.schema["symbol"] != pl.String:
        df = df.with_columns(pl.col("symbol").cast(pl.String))

    # 时间列统一重命名为 timestamp，并转为 Datetime。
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

    # 删除已不再需要的过滤列，例如 CME 的 position。
    if "filter" in config:
        for col in config["filter"]:
            if col in df.columns:
                df = df.drop(col)

    # 缩减投资范围。
    if max_symbols > 0 and "symbol" in df.columns:
        top_symbols = (
            df.group_by("symbol")
            .agg(pl.len().alias("n"))
            .sort("n", descending=True)
            .head(max_symbols)["symbol"]
        )
        df = df.filter(pl.col("symbol").is_in(top_symbols))

    return df.sort("timestamp", "symbol")


@cache
def _load_case_setup_yaml(case_study_id: str) -> dict:
    """缓存读取案例 setup.yaml；文件不存在时返回空字典。"""
    setup_path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    if not setup_path.exists():
        return {}
    with setup_path.open() as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def warmup_periods_for(case_study_id: str) -> int:
    """从 setup.yaml 解析各案例研究的预热期数量。

    返回 ``max(execution.allocator_lookback, max sweep allocator
    {vol_window, lookback})``。该逻辑替代硬编码的 ``warmup_periods=126``；
    旧常量会把调用方手工绑定到日频默认值，而非日频案例需要不同的 bar 数量，
    例如 crypto 为 240、nasdaq100 为 520、us_firm 为 12。

    未声明 allocator 窗口时返回 0；此时 ``load_backtest_prices_for`` 的无界回退路径
    会完全跳过前置天数计算。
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


# 各 allocator 窗口 bar 对应的自然日间距，按 setup.yaml 中的 cadence / bar_frequency
# token 索引。日频使用 1.5 倍系数吸收周末和市场假日；日内频率按纯交易时间计算，
# 不需要周末余量，因为价格 loader 的 start_date 过滤只会看到实际存在的时间戳。
# 月末月频近似使用一个自然月间距。
_CADENCE_CALENDAR_DAYS_PER_PERIOD: dict[str, float] = {
    # 日频。
    "daily_close": 1.5,
    "daily_ny_close": 1.5,
    # 周频。
    "weekly_friday_close": 7.0,
    "weekly_friday": 7.0,
    # 8 小时 funding 频率。
    "8_hour_funding_aligned": 1.0 / 3.0,
    # 股票日内微观结构：每个 RTH 交易日约 26 根 15 分钟 bar；
    # 再乘以 1.4 以计入周末。
    "15_minute": (1.0 / 26.0) * 1.4,
    # 月末月频。
    "monthly_month_end": 31.0,
}


def _calendar_days_per_period(case_study_id: str) -> float:
    """返回本案例 allocator 窗口中每根 bar 对应的自然日间距。

    读取 ``decision.entry_cadence``，或依次读取 ``decision.cadence``、
    ``decision.bar_frequency``，并返回加载预热前缀时用于向前回溯 start_date 的
    自然日乘数。无法识别 cadence token 时回退到日频 1.5 倍启发式，保持未知案例的旧行为。
    """
    setup = _load_case_setup_yaml(case_study_id)
    decision = setup.get("decision") or {}
    cadence = (
        decision.get("entry_cadence") or decision.get("cadence") or decision.get("bar_frequency")
    )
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
    """加载已按 ``canonical_window(case_study_id, label, split)`` 预裁剪的价格。

    当 ``warmup_periods > 0`` 时，加载窗口起点会向前扩展，使 ``inverse_vol``、
    ``risk_parity``、``hrp``、``mvo_ledoit_wolf`` 等滚动波动率 allocator 能看到
    窗口之前的历史，并在首次再平衡时生成数据驱动权重，而不是回退到中位数填补。
    窗口终点始终限制在 canonical window 末端。Engine 的 port_ret 只覆盖预测中的
    再平衡时间戳，因此额外前缀历史只供 allocator 滚动窗口使用，不进入收益聚合。

    参数：
        case_study_id：案例研究标识。
        label：目标标签，例如 ``"fwd_ret_21d"``。
        split：``"validation"``（默认）表示 folds 并集窗口；``"holdout"`` 表示
            ``setup.yaml::evaluation.{holdout_start, holdout_end}``。
        warmup_periods：调用方 allocator 所需的窗口前周期数，通常为
            ``strategy.allocation.vol_window`` 或 ``lookback``。大于 0 时，加载起点向前
            扩展，使 parquet 读取返回直到 canonical window 末端的完整前缀。
            为 0 时只加载 canonical window。
        **kwargs：转发给 :func:`load_backtest_prices`，包括 ``max_symbols``、
            ``frequency``、``include_quotes``。``kwargs`` 中显式传入的 ``start_date``
            或 ``end_date`` 优先于 canonical window。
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
            # 有界预热：按约 warmup_periods 根 allocator 窗口 bars 向前回溯 start_date，
            # 并使用 ``_CADENCE_CALENDAR_DAYS_PER_PERIOD`` 中各案例频率乘数换算为自然日。
            # 日频使用 1.5 倍以计入周末与假日，周频为 7 倍，月频为 31 倍，8 小时频率
            # 约 0.33 倍，15 分钟频率约 0.054 倍。旧实现统一使用 1.5 倍，导致日内
            # nasdaq100_microstructure 案例（520 个 15 分钟周期）多加载约 50 倍历史。
            # ``math.ceil`` 不能省略：浮点运算截断可能使
            # ``520 * (1.0/26.0) * 1.4`` 得到 27.999...，从而让日内案例的预热窗口
            # 静默少一根 bar。最少 7 天可以保证 parquet 至少读取完整一个自然周，
            # 即使 warmup_periods 很小，例如月频 us_firm 的 12 个周期。
            cal_per_period = _calendar_days_per_period(case_study_id)
            prefix_days = max(math.ceil(warmup_periods * cal_per_period), 7)
            kwargs.setdefault("start_date", (win[0] - timedelta(days=prefix_days)).isoformat())
    return load_backtest_prices(case_study_id, **kwargs)


# ---------------------------------------------------------------------------
# 解析考虑交易日历的计划。
# ---------------------------------------------------------------------------


def resolve_rebalance_timestamps(
    available_timestamps: pl.Series,
    cadence: str,
    calendar: str = "NYSE",
) -> pl.Series:
    """根据频率、日历和可用数据解析准确的再平衡时间戳。

    本函数不计算经过秒数，也不按固定间隔递进，而是选择符合声明计划的实际时间戳：

    - ``monthly_month_end`` → 每个自然月最后一个可用时间戳
    - ``weekly_friday_close`` / ``weekly_friday`` → 每个 ISO 周最后一个可用时间戳，
      通常为周五；若周五休市则为周四
    - ``daily_*`` → 每个可用时间戳
    - ``8_hour_*`` / ``15_min`` → 每个可用时间戳；数据本身已具有正确固定间隔粒度

    参数
    ----
    available_timestamps : pl.Series
        来自预测或价格、已经排序去重的时间戳。
    cadence : str
        setup.yaml 声明的再平衡频率。
    calendar : str
        交易日历名称，预留给后续交易时段筛选。

    返回
    ----
    pl.Series
        符合声明计划的 available_timestamps 子集。
    """
    if available_timestamps.is_empty():
        return available_timestamps

    ts = available_timestamps.unique().sort()

    if cadence == "monthly_month_end":
        # 每个自然月最后一个可用交易时段。
        df = pl.DataFrame({"ts": ts}).with_columns(
            year=pl.col("ts").dt.year(),
            month=pl.col("ts").dt.month(),
        )
        month_ends = (
            df.group_by("year", "month").agg(pl.col("ts").max().alias("rebal_ts")).sort("rebal_ts")
        )
        return month_ends["rebal_ts"]

    if cadence in {"weekly", "weekly_friday", "weekly_friday_close"}:
        # 每个 ISO 周最后一个可用交易时段。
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

    # 其他频率包括 daily、8_hour、15_min 等；数据已经具有正确粒度，
    # 因此每个时间戳都有效。
    return ts


# ---------------------------------------------------------------------------
# 再平衡降频。
# ---------------------------------------------------------------------------


@cache
def get_rebalance_step(case_study: str, label: str) -> int:
    """从 setup.yaml 返回各标签的 vectorized 回测降频步长。

    Step 表示每次交易需要前进的计划槽位数，用于避免持有期重叠。它是
    `(case study, label)` 对的设计期属性，写在各案例 ``config/setup.yaml`` 的
    ``labels.rebalance_step`` 下；运行时不做任何推断。

    参数
    ----
    case_study : str
        案例研究标识，例如 ``"sp500_options"``。
    label : str
        标签名称，例如 ``"ret_to_expiry"``。

    返回
    ----
    int
        再平衡步长，必须 >= 1。

    异常
    ----
    KeyError
        setup.yaml 中缺少 ``labels.rebalance_step[label]`` 时抛出。
        新标签必须显式登记。
    """
    # 始终读取 CASE_STUDIES_DIR 下的权威 setup.yaml，不使用经 ML4T_OUTPUT_DIR
    # 重定向的 get_case_study_dir() 路径。再平衡步长属于配置而非输出，测试必须读取
    # 真实声明值。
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


def thin_to_rebalance_dates(
    predictions: pl.DataFrame,
    cadence: str = "",
    step: int = 1,
    time_col: str = "timestamp",
) -> pl.DataFrame:
    """将预测降频至互不重叠的再平衡日期。

    Vectorized 回测采用两步降频：

    1. **日历对齐**：只保留符合声明再平衡频率的预测时间戳，例如
       ``weekly_friday`` 只保留周五，``monthly_month_end`` 只保留月末。
    2. **非重叠降频**：在已对齐日历的日期中每隔 ``step`` 个保留一个，避免前瞻收益
       窗口重叠。调用方通过 :func:`get_rebalance_step` 提供 ``step``；该函数从案例
       setup.yaml 的 ``labels.rebalance_step`` 查询。

    参数
    ----
    predictions : pl.DataFrame
        必须包含 ``time_col``，默认为 ``"timestamp"``。
    cadence : str
        setup.yaml 声明的再平衡频率，例如 ``"monthly_month_end"``。
    step : int
        每次交易前进的计划槽位数。1 表示保留每个日历对齐日期，且必须 >= 1。
    time_col : str
        时间戳列名。

    返回
    ----
    pl.DataFrame
        只包含非重叠再平衡时间记录的 DataFrame。
    """
    all_dates = predictions[time_col].unique().sort()
    n_dates = len(all_dates)
    if n_dates <= 1:
        return predictions

    # 第 1 步：解析考虑交易日历的计划。
    schedule_dates = resolve_rebalance_timestamps(all_dates, cadence)

    # 第 2 步：应用设计期声明的非重叠步长。
    if step > 1:
        schedule_dates = schedule_dates.gather_every(step)

    # 使用 semi-join 筛选，避免 Polars is_in 精度不匹配；
    # group_by().agg(max) 可能改变 Datetime 精度。
    schedule_df = pl.DataFrame({time_col: schedule_dates})
    if schedule_df[time_col].dtype != predictions[time_col].dtype:
        schedule_df = schedule_df.cast({time_col: predictions[time_col].dtype})
    return predictions.join(schedule_df, on=time_col, how="semi")


# ---------------------------------------------------------------------------
# 共享 allocator 指标。
# ---------------------------------------------------------------------------


def _periods_per_year_from_ann_factor(ann_factor: float) -> int:
    """将年化因子 sqrt(N) 还原为每年期数。"""
    return max(1, round(ann_factor**2))


def compute_allocator_metrics(
    port_returns: pl.Series | list[float],
    weights_df: pl.DataFrame | None = None,
    ann_factor: float = np.sqrt(252),
    time_col: str = "timestamp",
    cost_rate: float = 0.0,
) -> dict:
    """使用 ml4t-diagnostic PortfolioAnalysis 计算 allocator 汇总指标。

    参数：
        port_returns：逐周期总收益率的 Series 或列表。cost_rate > 0 时，
            在函数内部计算经换手率调整的净收益率。
        weights_df：可选的 [timestamp, symbol, weight] DataFrame，
            用于计算集中度和换手率指标。
        ann_factor：年化因子，即每年期数的平方根。
        time_col：weights_df 中的时间列名。
        cost_rate：应用于换手率的逐周期成本率，例如 0.001 表示 10 bps。
            大于 0 时，净收益 = 总收益 - 换手率 * cost_rate。

    返回：
        字典，包含 PortfolioAnalysis 的收益类指标，以及换手率、HHI、有效押注数和
        最大权重等权重类指标。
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

    # 权重类指标；先计算，供成本扣减使用。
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

    # 传入 cost_rate 时扣除交易成本。
    if cost_rate > 0 and turnover_per_period is not None:
        n = min(len(rets), len(turnover_per_period))
        rets = rets[:n] - turnover_per_period[:n] * cost_rate
    elif cost_rate > 0:
        rets = rets - avg_turnover * cost_rate

    # 通过 PortfolioAnalysis 计算收益类指标。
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
    """按 Sharpe 对模型变体排序，并对最佳模型进行 raw-K 选择偏差调整。

    本函数用于对自定义收益字典进行一次性 DSR 分析。采用 **raw-K** 试验计数，
    不使用 Marchenko-Pastur 或 effective-rank 校正，因此模型变体彼此相关时会高估
    试验数量。

    对主要或持久化 DSR 数值，应优先使用 cohort_metrics 表：

        BacktestExplorer(cs).deflated_sharpe(stage="signal")

    该表同时提供库维护者建议作为默认值的 effective-rank（ER）DSR，以及用于
    敏感性分析的 MP 和 raw-K 结果。

    每个变体分别得到 Sharpe ratio 和单独的 PSR，即未做多重检验校正的 skill 概率。
    最佳变体还会得到 DSR 字段，用于展示在 K 个受检策略中进行选择后，选择偏差如何
    下调观测 Sharpe。

    参数：
        returns_by_source：模型名称到收益序列的映射字典。
        periods_per_year：每年的年化期数。

    返回：
        按 Sharpe 降序排列的 DataFrame，列包括 source、sharpe、psr_pvalue、
        deflated_sharpe、expected_max_sharpe、dsr_pvalue、significant、is_best。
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

    # 逐变体 PSR：单独的 skill 概率，不做多重检验校正。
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

    # 在全部变体上聚合 DSR，对 best-of-K 进行选择偏差调整。
    # 删除零方差收益序列，例如测试数据中的常数或全零收益。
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

    # 按 Sharpe 识别最佳变体。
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

    # 按 Sharpe 降序排列，使最佳变体位于第 0 行。
    df = pl.DataFrame(rows).sort("sharpe", descending=True)
    return df


def print_stage_dsr_summary(
    explorer,
    *,
    stages: tuple[str, ...] = ("signal", "allocation", "cost_sensitivity", "risk_overlay"),
    top_n: int = 20,
    head: int = 10,
) -> None:
    """为案例研究 explorer 打印各阶段 DSR / PSR 表。

    “尝试 K 个变体后，领先者是否仍具有 skill？”这一选择偏差问题适用于 pipeline
    的每个阶段，而不仅是信号阶段。本辅助函数遍历四个阶段，打印各阶段的领先者表，
    其中包含逐变体 PSR 与领先者 DSR；没有数据的阶段静默跳过。
    """
    for stage in stages:
        try:
            table = explorer.deflated_sharpe(stage=stage, top_n=top_n)
        except ValueError as exc:
            if "zero variance" in str(exc).lower():
                print(f"\n--- DSR @ {stage}: skipped ({exc}) ---")
                continue
            raise
        except Exception as exc:  # pragma: no cover
            print(f"\n--- DSR @ {stage}: error ({exc}) ---")
            continue
        if table is None or table.is_empty():
            continue
        print(f"\n--- DSR @ {stage} (K={table.height}) ---")
        print(table.head(head))


def infer_session_alignment(calendar: str | None) -> bool:
    """判断收益率是否需要按交易时段对齐。"""
    return bool(calendar and "CME" in str(calendar).upper())


def _extract_session_aligned_returns(result: BacktestResult) -> pl.DataFrame:
    """ml4t-backtest 辅助函数遇到 dtype 问题时，重建按交易时段对齐的收益率。"""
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
    """从 BacktestResult 提取带日期的日收益率。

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
    """将带时间戳的周期收益率聚合为日收益率。

    对 CME 风格交易时段，在条件允许时使用 session-date 分配。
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
# 提取配置。
# ---------------------------------------------------------------------------


def get_backtest_config(case_study_id: str) -> BacktestConfig:
    """从 setup.yaml 提取回测配置。

    将异构 costs 配置统一为 `(commission_bps, slippage_bps)` 对。

    参数：
        case_study_id：案例研究标识。

    返回：
        包含标准化成本和执行参数的 BacktestConfig。
    """
    case_dir = get_case_study_dir(case_study_id)
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    market_semantics = resolve_market_semantics(case_study_id, setup)

    labels = setup["labels"]
    evaluation = setup["evaluation"]
    decision = setup.get("decision", {})
    mapping = setup.get("mapping", {})
    costs = setup.get("costs", {})

    # 将成本统一为 (commission_bps, slippage_bps)。
    commission_bps, slippage_bps = _normalize_costs(costs, case_study_id)

    # 根据 mapping 状态空间 token 判断是否为 long/short。
    # 单边空头状态，例如 short_straddle_hedged，不应触发截面 long/short 构建。
    position_space = str(mapping.get("position_state_space", "long_only")).strip().lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", position_space) if tok]
    long_short = "long" in tokens and "short" in tokens

    # 解析频率，优先级为 entry_cadence > cadence > bar_frequency > 默认值。
    cadence = (
        decision.get("entry_cadence")
        or decision.get("cadence")
        or decision.get("bar_frequency")
        or "monthly_month_end"
    )

    backtest_block = setup.get("backtest", {}) or {}
    rebalance_block = backtest_block.get("rebalance", {}) or {}
    default_rebal = rebalance_block.get("default", {}) or {}

    # Engine 层执行默认值只有一个权威来源。Notebooks 不得声明本地 INITIAL_CASH /
    # SHARE_TYPE 常量。迁移期间可回退到旧 notebook 默认值，但案例 setup.yaml 应显式
    # 声明 ``execution:`` 块。
    execution = setup.get("execution", {}) or {}
    initial_cash = float(execution.get("initial_cash", 100_000.0))
    share_type = str(execution.get("share_type", "integer"))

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
    )


def get_benchmark_rebalance_thresholds(case_study_id: str) -> tuple[float, float]:
    """返回 benchmark profile 的 (min_weight_change, min_trade_value)。

    读取自 setup.yaml:backtest.rebalance.benchmark。完整投资范围等权 benchmark
    需要关闭阈值，因为对任何合理规模的投资范围，逐资产权重 1/N 都可能低于默认 0.5%。
    因此该 profile 通常返回 (0.0, 0.0)。未声明 benchmark 块时回退到默认 profile。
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

    返回：
        (commission_bps, slippage_bps)，两者单位均为 basis point。
    """
    if not costs or costs.get("class") == "negligible":
        return 0.0, 0.0

    # 多数案例使用 per_leg_cost_bps_range 的中点。
    if "per_leg_cost_bps_range" in costs:
        lo, hi = costs["per_leg_cost_bps_range"]
        midpoint = (lo + hi) / 2
        # 佣金与滑点大致按 60/40 拆分。
        return midpoint * 0.6, midpoint * 0.4

    # Crypto：包含 taker/maker 的 fee_schedule。
    if "fee_schedule" in costs:
        fee = costs["fee_schedule"]
        taker = fee.get("taker_bps", 4)
        maker = fee.get("maker_bps", 2)
        # 保守使用 taker 费率；多数零售交易属于 taker。
        return float(taker), 1.0  # 高流动性 crypto 的最低滑点估计。

    # 双边成本。
    if "round_trip_cost_bps" in costs:
        rt = costs["round_trip_cost_bps"]
        per_leg = rt / 2
        return per_leg * 0.6, per_leg * 0.4

    # 回退路径覆盖 cme_futures（commission_per_contract + spread_ticks）和其他
    # 非标准成本结构。CME 期货若要准确换算 bps，需要逐合约名义价值；
    # 对 30 个产品的投资范围而言，合计 7 bps 是合理的聚合估计。
    return 5.0, 2.0
