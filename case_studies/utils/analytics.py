"""案例研究 insights notebooks 的跨数据集分析工具。

使用直接 registry 查询替代各 notebook 自行加载 JSON 的模式。
每个函数都返回可直接用于分析和可视化的 Polars DataFrame。

用法::

    from case_studies.utils.analytics import (
        CASE_STUDY_IDS, PRIMARY_LABELS, SHORT_NAMES, DATASET_META,
        load_model_ic, load_best_ic_per_family, load_chapter_backtests,
    )
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl

from case_studies.utils.backtest_presets import cost_view, strategy_view
from case_studies.utils.notebook_contracts import degenerate_prediction_sql
from utils.paths import REPO_ROOT

CASE_STUDY_META = {
    "etfs": {"display_name": "ETFs", "chapter_track": "Ch6 to Ch21"},
    "crypto_perps_funding": {
        "display_name": "Crypto Perps Funding",
        "chapter_track": "Ch6 to Ch12",
    },
    "nasdaq100_microstructure": {
        "display_name": "NASDAQ-100 Microstructure",
        "chapter_track": "Ch6 to Ch12",
    },
    "sp500_equity_option_analytics": {
        "display_name": "S&P 500 Equity+Options",
        "chapter_track": "Ch6 to Ch21",
    },
    "us_firm_characteristics": {
        "display_name": "US Firm Characteristics",
        "chapter_track": "Ch6 to Ch14",
    },
    "fx_pairs": {"display_name": "FX Pairs", "chapter_track": "Ch6 to Ch17"},
    "cme_futures": {"display_name": "CME Futures", "chapter_track": "Ch6 to Ch17"},
    "sp500_options": {
        "display_name": "S&P 500 Options",
        "chapter_track": "Ch6 to Ch21",
    },
    "us_equities_panel": {
        "display_name": "US Equities Panel",
        "chapter_track": "Ch6 to Ch14",
    },
}

DISPLAY_NAMES = {k: v["display_name"] for k, v in CASE_STUDY_META.items()}
CHAPTER_TRACKS = {k: v["chapter_track"] for k, v in CASE_STUDY_META.items()}

# ---------------------------------------------------------------------------
# Canonical metadata：单一来源，替代 notebooks 中重复的字典。
# ---------------------------------------------------------------------------

CASE_STUDY_IDS = list(CASE_STUDY_META.keys())

PRIMARY_LABELS = {
    "etfs": "fwd_ret_21d",
    "crypto_perps_funding": "fwd_ret_8h",
    "nasdaq100_microstructure": "fwd_ret_15m",
    "sp500_equity_option_analytics": "fwd_ret_5d",
    "us_firm_characteristics": "fwd_ret_1m",
    "fx_pairs": "fwd_ret_1d",
    "cme_futures": "fwd_ret_5d",
    "sp500_options": "ret_to_expiry",
    "us_equities_panel": "fwd_ret_1d",
}

SHORT_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NQ100",
    "sp500_equity_option_analytics": "SP500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX",
    "cme_futures": "CME Futures",
    "sp500_options": "SP500 Options",
    "us_equities_panel": "US Equities",
}

DATASET_META = {
    "etfs": {"frequency": "Daily", "entities": 99, "horizon": "21d"},
    "crypto_perps_funding": {"frequency": "8-hourly", "entities": 21, "horizon": "8h"},
    "nasdaq100_microstructure": {"frequency": "15-min", "entities": 114, "horizon": "15m"},
    "sp500_equity_option_analytics": {"frequency": "Daily", "entities": 638, "horizon": "5d"},
    "us_firm_characteristics": {"frequency": "Monthly", "entities": 2483, "horizon": "1m"},
    "fx_pairs": {"frequency": "Daily", "entities": 20, "horizon": "1d"},
    "cme_futures": {"frequency": "Daily", "entities": 30, "horizon": "5d"},
    "sp500_options": {"frequency": "Daily", "entities": 612, "horizon": "dh-10d"},
    "us_equities_panel": {"frequency": "Daily", "entities": 3199, "horizon": "1d"},
}

CADENCE_MAP = {
    "etfs": "monthly",
    "crypto_perps_funding": "8-hourly",
    "nasdaq100_microstructure": "15-min",
    "cme_futures": "monthly",
    "fx_pairs": "daily",
    "sp500_equity_option_analytics": "monthly",
    "sp500_options": "monthly",
    "us_equities_panel": "daily",
    "us_firm_characteristics": "monthly",
}


# ---------------------------------------------------------------------------
# 内部辅助函数。
# ---------------------------------------------------------------------------


def _cs_dir(case_study: str | None = None) -> Path:
    """解析案例研究根目录，并遵守 ML4T_OUTPUT_DIR 以隔离测试。"""
    import os

    output_dir = os.environ.get("ML4T_OUTPUT_DIR")
    if output_dir:
        base = Path(output_dir)
        if case_study and (base / case_study / "run_log" / "registry.db").exists():
            return base
    return REPO_ROOT / "case_studies"


def _registry_path(case_study: str) -> Path:
    return _cs_dir(case_study) / case_study / "run_log" / "registry.db"


def _query(db_path: Path, sql: str, params: tuple = ()) -> pl.DataFrame:
    """在 registry 上执行 SQL，并返回 Polars DataFrame。"""
    if not db_path.exists():
        return pl.DataFrame()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            return pl.DataFrame()
        return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 模型 IC 查询。
# ---------------------------------------------------------------------------


def load_model_ic(
    families: list[str] | str | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
) -> pl.DataFrame:
    """加载指定模型族在各案例研究中的 IC 指标。

    返回的 DataFrame 包含以下列：
        case_study, family, config_name, label, split,
        checkpoint_value, ic_mean, ic_std

    参数
    ----
    families : str or list of str, optional
        可选。筛选指定模型族，例如 "linear" 或 ["gbm", "deep_learning"]。
        None 表示全部模型族。
    split : str
        用于筛选的预测 split，可为 "validation" 或 "holdout"。
    case_studies : list of str, optional
        可选的案例研究列表。None 表示全部。
    """
    if isinstance(families, str):
        families = [families]
    cs_list = case_studies or CASE_STUDY_IDS

    frames = []
    for cs_id in cs_list:
        db_path = _registry_path(cs_id)
        if not db_path.exists():
            continue

        family_clause = ""
        params: list = []
        if families:
            placeholders = ",".join("?" * len(families))
            family_clause = f"AND t.family IN ({placeholders})"
            params.extend(families)

        params.append(split)

        sql = f"""
            SELECT
                t.family,
                t.config_name,
                t.label,
                p.split,
                p.checkpoint_value,
                p.prediction_hash,
                pm.ic_mean,
                pm.ic_std
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE 1=1 {family_clause}
              AND p.split = ?
              {degenerate_prediction_sql("p.prediction_hash")}
            ORDER BY pm.ic_mean DESC NULLS LAST
        """
        df = _query(db_path, sql, tuple(params))
        if len(df) > 0:
            # 转为预期类型，处理空聚合产生的 Null 类型列。
            col_types = {"checkpoint_value": pl.Int64, "ic_mean": pl.Float64, "ic_std": pl.Float64}
            casts = [
                pl.col(c).cast(t, strict=False) for c, t in col_types.items() if c in df.columns
            ]
            if casts:
                df = df.with_columns(casts)
            frames.append(df.with_columns(pl.lit(cs_id).alias("case_study")))

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal")


def resolve_best_prediction(
    case_study: str,
    label: str,
    *,
    family: str = "gbm",
    split: str = "validation",
) -> dict:
    """返回 `(case_study, label, family)` 的 rank-1 预测集 metadata。

    从 `prediction_metrics` 中解析 IC 最佳的预测集，按 `ic_mean` 降序排列。
    第 16/17 章等下游 notebooks 可以借此使用已登记上游预测，而无需硬编码 hash。

    返回
    ----
    dict
        键包括：prediction_hash, config_name, ic_mean, ic_std, family, label, split。

    异常
    ----
    RuntimeError
        没有预测集匹配 `(case_study, label, family, split)` 时抛出。
    """
    df = (
        load_model_ic([family], split=split, case_studies=[case_study])
        .filter(pl.col("label") == label)
        .filter(pl.col("ic_mean").is_not_null())
        .sort("ic_mean", descending=True)
    )
    if df.is_empty():
        raise RuntimeError(
            f"No {family} predictions with non-null ic_mean for "
            f"{case_study}/{label}/{split} in registry.db. "
            f"Run the {family} training notebook for {case_study} before this notebook."
        )
    return df.row(0, named=True)


def load_classification_metrics(
    families: list[str] | str | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
) -> pl.DataFrame:
    """从 registries 加载 AUC-ROC、accuracy 等分类指标。

    返回的 DataFrame 包含以下列：
        case_study, family, config_name, label, split,
        ic_mean, auc_roc, accuracy, balanced_accuracy, log_loss, brier_score, auc_pr
    """
    if isinstance(families, str):
        families = [families]
    cs_list = case_studies or CASE_STUDY_IDS

    frames = []
    for cs_id in cs_list:
        db_path = _registry_path(cs_id)
        if not db_path.exists():
            continue

        family_clause = ""
        params: list = []
        if families:
            placeholders = ",".join("?" * len(families))
            family_clause = f"AND t.family IN ({placeholders})"
            params.extend(families)

        params.append(split)

        sql = f"""
            SELECT
                t.family,
                t.config_name,
                t.label,
                p.split,
                pm.ic_mean,
                pm.auc_roc,
                pm.accuracy,
                pm.balanced_accuracy,
                pm.log_loss,
                pm.brier_score,
                pm.auc_pr,
                pm.task_type
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE 1=1 {family_clause}
              AND p.split = ?
              AND pm.task_type = 'classification'
            ORDER BY pm.auc_roc DESC NULLS LAST
        """
        df = _query(db_path, sql, tuple(params))
        if len(df) > 0:
            frames.append(df.with_columns(pl.lit(cs_id).alias("case_study")))

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal")


def load_best_ic_per_family(
    families: list[str] | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
    use_primary_label: bool = True,
) -> pl.DataFrame:
    """返回各案例、各模型族的最佳 IC，每个 family-case_study 对应一行。

    返回：case_study, display_name, family, config_name, label, ic_mean。
    """
    all_ic = load_model_ic(families, split=split, case_studies=case_studies)
    if all_ic.is_empty():
        return pl.DataFrame()

    if use_primary_label:
        label_rows = [
            {"case_study": cs, "primary_label": lbl} for cs, lbl in PRIMARY_LABELS.items()
        ]
        label_df = pl.DataFrame(label_rows)
        all_ic = all_ic.join(label_df, on="case_study").filter(
            pl.col("label") == pl.col("primary_label")
        )

    best = (
        all_ic.sort("ic_mean", descending=True, nulls_last=True)
        .group_by(["case_study", "family"])
        .first()
        .select("case_study", "family", "config_name", "label", "ic_mean")
    )

    # 增加展示名称。
    name_rows = [{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()]
    name_df = pl.DataFrame(name_rows)
    best = best.join(name_df, on="case_study", how="left")

    return best.sort(["case_study", "family"])


# ---------------------------------------------------------------------------
# 回测查询。
# ---------------------------------------------------------------------------


_CHAPTER_TO_STAGE = {
    "ch16": "signal",
    "ch17": "allocation",
    "ch18": "cost_sensitivity",
    "ch19": "risk_overlay",
}


def load_chapter_backtests(
    chapter: str,
    *,
    stage: str | None = None,
    case_studies: list[str] | None = None,
    metrics: list[str] | None = None,
) -> pl.DataFrame:
    """加载各案例研究在指定 pipeline 阶段的回测结果。

    返回的 DataFrame 包含以下列：
        case_study, display_name, backtest_hash, prediction_hash,
        family, config_name, label, spec_json,
        并为 sharpe、sortino 等每项指标提供一列。

    参数
    ----
    chapter : str
        旧版章节标签，例如 "ch16"；自动映射到 stage。
    stage : str, optional
        可选的 pipeline 阶段；传入后覆盖 chapter 映射。
    case_studies : list of str, optional
        可选的案例研究列表。None 表示全部。
    metrics : list of str, optional
        可选的待透视指标列表。None 表示全部可用指标。
    """
    cs_list = case_studies or CASE_STUDY_IDS
    resolved_stage = stage or _CHAPTER_TO_STAGE.get(chapter, chapter)

    frames = []
    for cs_id in cs_list:
        db_path = _registry_path(cs_id)
        if not db_path.exists():
            continue

        # 优先使用 stage 列；对尚未迁移的数据库回退到 spec_json LIKE。
        sql = """
            SELECT
                b.backtest_hash,
                b.prediction_hash,
                b.spec_json,
                t.family,
                t.config_name,
                t.label,
                bm.*
            FROM backtest_runs b
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = ?
        """
        df = _query(db_path, sql, (resolved_stage,))
        if len(df) > 0:
            frames.append(df.with_columns(pl.lit(cs_id).alias("case_study")))

    if not frames:
        return pl.DataFrame()

    result = pl.concat(frames, how="diagonal_relaxed")

    # 只选择请求的指标列。
    if metrics:
        # 保留 metadata 列与请求的指标列。
        meta_cols = [
            "case_study",
            "backtest_hash",
            "prediction_hash",
            "spec_json",
            "family",
            "config_name",
            "label",
        ]
        keep = [c for c in meta_cols if c in result.columns]
        keep += [c for c in metrics if c in result.columns]
        result = result.select(keep)

    # 删除 bm.* 连接产生的内部列。
    drop_cols = [c for c in ["computed_at"] if c in result.columns]
    if drop_cols:
        result = result.drop(drop_cols)

    # 增加展示名称。
    name_rows = [{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()]
    name_df = pl.DataFrame(name_rows)
    result = result.join(name_df, on="case_study", how="left")

    return result


# ---------------------------------------------------------------------------
# Spec 解析辅助函数。
# ---------------------------------------------------------------------------


def parse_backtest_spec(spec_json: str) -> dict:
    """将回测 spec_json 字符串解析为字典。"""
    return json.loads(spec_json)


def extract_cost_bps(spec_json: str) -> float:
    """从回测 spec 提取以 bps 计的总成本，即佣金加滑点。"""
    spec = parse_backtest_spec(spec_json)
    costs = cost_view(spec)
    return float(costs.get("commission_bps", 0.0)) + float(costs.get("slippage_bps", 0.0))


def extract_allocator(spec_json: str) -> str:
    """从回测 spec 提取资产配置方法。"""
    spec = parse_backtest_spec(spec_json)
    allocation = strategy_view(spec).get("allocation") or {}
    return allocation.get("method", "unknown")


# nasdaq100_microstructure 部署的是第 20.4 节开发的 cost-feasible *ensemble* carrier。
# resolve_canonical_rank1_lineage 返回的是未部署、完整投资范围的 val-max GBM，
# 因此这里固定 ensemble 的 training hash 和 validation 回测。详见 agents
# UNCERTAINTY_ARCHITECTURE / 第 20 章审计。
_NASDAQ_ENSEMBLE_TRAINING_HASH = "a9f04b886b9a"
_NASDAQ_ENSEMBLE_VAL_HASH = "4e939dee0a5f"


def _strategy_signature(spec_json: str) -> str:
    """返回回测的“信号 + 资产配置”身份，不计成本。

    成本扫描固定策略，只改变佣金与滑点，因此同一 carrier 的全部成本网格运行共享该
    signature。单个 training hash 可能包含多个 carrier，例如纯信号等权序列与 allocator
    序列并存；按 signature 匹配可以选择已部署版本，而不是同级兄弟版本。
    """
    sv = strategy_view(parse_backtest_spec(spec_json))
    return json.dumps([sv.get("signal"), sv.get("allocation")], sort_keys=True)


def load_carrier_cost_curves(case_studies: list[str] | None = None) -> pl.DataFrame:
    """返回各案例研究*已部署 carrier*的成本敏感性曲线。

    Carrier 由 ``resolve_canonical_rank1_lineage`` 解析，是 signal、allocation 与
    risk-overlay 阶段中 validation Sharpe 最高的配置。第 18 章成本扫描固定该 carrier
    的信号与资产配置，只改变佣金和滑点，因此这里推导的盈亏平衡点表示 carrier 自身
    的成本存活能力，而不是零成本下偶然最佳的 allocator；后者未必是部署策略。
    记录按 carrier 的精确策略 signature 匹配，因此共享 training hash 的兄弟序列，
    例如纯信号等权运行，会被排除。

    返回 validation split 的 tidy rows：``[case_study, display_name, cadence, label,
    allocator, cost_bps, sharpe, total_return, max_drawdown]``，并在各案例内部按
    ``cost_bps`` 排序。
    """
    # 延迟导入可避免模块加载循环；strategy_analysis 更重。
    from case_studies.utils.strategy_analysis import resolve_canonical_rank1_lineage

    cs_list = case_studies or CASE_STUDY_IDS
    cost_sql = """
        SELECT b.spec_json, t.label, bm.sharpe, bm.total_return, bm.max_drawdown
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE b.stage = 'cost_sensitivity' AND p.split = 'validation'
          AND p.training_hash = ?
    """

    frames = []
    for cs_id in cs_list:
        db_path = _registry_path(cs_id)
        if not db_path.exists():
            continue

        # 解析已部署 carrier 的 training hash 与策略 spec。
        if cs_id == "nasdaq100_microstructure":
            training_hash = _NASDAQ_ENSEMBLE_TRAINING_HASH
            spec_df = _query(
                db_path,
                "SELECT spec_json FROM backtest_runs WHERE backtest_hash LIKE ?",
                (_NASDAQ_ENSEMBLE_VAL_HASH + "%",),
            )
        else:
            try:
                lin = resolve_canonical_rank1_lineage(cs_id)
            except Exception:
                continue
            training_hash = lin.get("training_hash")
            spec_df = _query(
                db_path,
                "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
                (lin.get("val_backtest_hash"),),
            )
        if not training_hash or spec_df.is_empty():
            continue
        carrier_sig = _strategy_signature(spec_df["spec_json"][0])

        df = _query(db_path, cost_sql, (training_hash,))
        if df.is_empty():
            continue
        df = df.with_columns(
            cost_bps=pl.col("spec_json").map_elements(extract_cost_bps, return_dtype=pl.Float64),
            allocator=pl.col("spec_json").map_elements(extract_allocator, return_dtype=pl.Utf8),
            signature=pl.col("spec_json").map_elements(_strategy_signature, return_dtype=pl.Utf8),
            case_study=pl.lit(cs_id),
        ).filter(pl.col("signature") == carrier_sig)
        if df.is_empty():
            continue
        frames.append(
            df.select(
                "case_study",
                "label",
                "allocator",
                "cost_bps",
                "sharpe",
                "total_return",
                "max_drawdown",
            )
        )

    if not frames:
        return pl.DataFrame()

    result = pl.concat(frames, how="diagonal_relaxed")
    # Signature 匹配的 carrier 在每个成本水平应只有一行；若仍有重复，
    # 以确定性方式保留 Sharpe 最佳记录。
    result = result.sort(["case_study", "cost_bps", "sharpe"]).unique(
        subset=["case_study", "cost_bps"], keep="last", maintain_order=True
    )
    name_df = pl.DataFrame([{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()])
    return (
        result.join(name_df, on="case_study", how="left")
        .with_columns(cadence=pl.col("case_study").replace(CADENCE_MAP))
        .sort("case_study", "cost_bps")
    )
