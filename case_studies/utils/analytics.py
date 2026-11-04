"""供案例研究洞察笔记本使用的跨数据集分析工具。

用直接查询注册表的方式，替代各笔记本自行加载 JSON 的做法。每个函数都返回可直接用于分析和可视
化的 Polars DataFrame。

Usage::

    from case_studies.utils.analytics import (
        CASE_STUDY_IDS, PRIMARY_LABELS, SHORT_NAMES, DATASET_META,
        load_model_ic, load_best_ic_per_family, load_chapter_backtests,
    )
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from case_studies.utils.backtest_presets import cost_view, strategy_view
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    full_coverage_prediction_sql,
)
from utils.paths import REPO_ROOT, get_case_study_dir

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
# 规范元数据（单一来源，替代笔记本中的重复字典）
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
# 内部辅助函数
# ---------------------------------------------------------------------------


def _cs_dir(case_study: str | None = None) -> Path:
    """解析案例研究根目录；为隔离测试而遵循 ML4T_OUTPUT_DIR。"""
    import os

    output_dir = os.environ.get("ML4T_OUTPUT_DIR")
    if output_dir:
        base = Path(output_dir)
        if case_study and (base / case_study / "run_log" / "registry.db").exists():
            return base
    return REPO_ROOT / "case_studies"


def registry_path(case_study: str) -> Path:
    return _cs_dir(case_study) / case_study / "run_log" / "registry.db"


# 即使结果为空，`load_model_ic` 也会保留其记录列。查询没有匹配行是正常状态，例如刚创建的预览工作区，
# 或尚未运行模型阶段的案例研究；调用方无法仅凭返回形状判断它是否故障。它仍可供下游继续使用：
# `frame["prediction_hash"]` 和 `frame.filter(...)` 可用于带 schema 的空数据帧，但若结果是完全没有列
# 的 `pl.DataFrame()` 则会报错。此处保留空结果，只固定其结构。
MODEL_IC_SCHEMA: dict[str, pl.DataType] = {
    "family": pl.String,
    "config_name": pl.String,
    "label": pl.String,
    "split": pl.String,
    "checkpoint_value": pl.Int64,
    "prediction_hash": pl.String,
    "ic_mean": pl.Float64,
    "ic_std": pl.Float64,
    "ic_n_days": pl.Float64,
    "case_study": pl.String,
    "coverage_enforced": pl.Boolean,
}


def _has_column(db_path: Path, table: str, column: str) -> bool:
    """判断此注册表中的 ``table`` 是否包含 ``column``。

    随着新指标加入，指标表会增加列；因此注册表包含哪些列，取决于最近一次写入时间以及其中保存的
    任务类型。在 SELECT 中引用不存在的列会直接报错，而不是返回空值。
    """
    # 使用 `closing`，而不是直接使用 `with`：sqlite3.Connection 的上下文管理器会提交或回滚事务，但不
    # 会关闭连接，因此此处每次调用都会泄漏一个连接，并使解释器在渲染输出中报告
    # "ResourceWarning: unclosed database"。
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
            return any(row[1] == column for row in db.execute(f"PRAGMA table_info({table})"))
    except sqlite3.Error:
        return False


def _query(db_path: Path, sql: str, params: tuple = ()) -> pl.DataFrame:
    """在注册表上执行 SQL，并返回 Polars DataFrame。"""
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
# 模型 IC 查询
# ---------------------------------------------------------------------------


def load_model_ic(
    families: list[str] | str | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
    require_full_coverage: bool = True,
    exclude_prediction_hashes: Iterable[str] | None = None,
) -> pl.DataFrame:
    """加载指定模型家族在各案例研究中的 IC 指标。

    返回包含以下列的 DataFrame：
        case_study, family, config_name, label, split,
        checkpoint_value, ic_mean, ic_std, ic_n_days

    返回 ``ic_n_days``，使并排比较两个家族的调用方能够核实实际评估时段是否一致，而不是自行假设。
    下文的覆盖率界线分别在每个 ``(split, family, label)`` 内确定，因此不同家族即使各自都达到最大
    覆盖率，也可能是在不同时间窗口上比较，且不会有提示说明这一点。

    同一家族可能保存覆盖不同决策日数量的预测集，因为运行中途失败时，已完成折的行仍会注册。各组
    分数是在不同时间段上求平均的，因此比较分数时既比较了模型，也比较了时间段；窗口较短的通常
    得分更高。因此，返回前会在每个 ``(split, family, label)`` 内，只保留 ``ic_n_days`` 最大的行。

    排序完全确定：先按 ``ic_mean`` 降序，再按 ``prediction_hash`` 排序，因此并列时取第一行的调用方
    在任何机器上都会得到同一行。

    **这是诊断查询，不用于筛选。** 整个流程不会根据 IC 排名选出配置；配置依据验证集回测 Sharpe
    确定。见 ``reference/CASE_STUDY_PIPELINE.md``。

    Parameters
    ----------
    families : str or list of str, optional
        筛选指定家族（例如 "linear"、["gbm", "deep_learning"]）。None 表示返回所有家族。
    split : str
        要筛选的预测拆分（"validation" 或 "holdout"）。
    case_studies : list of str, optional
        要查询的案例研究。None 表示全部。
    require_full_coverage : bool
        每个 (split, family, label) 仅保留覆盖率最高的行。设为 False 可盘点所有已评分结果，但不同行
        之间不可比较。
    exclude_prediction_hashes : iterable of str, optional
        要排除的预测集。排除操作既应用于覆盖率界线的计算**内部**，也应用于界线之外的行筛选，这样
        被排除的行就不会设定其余行必须达到的最大值。查询返回后再排除并不等价：覆盖率界线取自
        整个群体的最大值；若覆盖率最高的行被排除，该家族的所有其他行也会随之被移除，家族将彻底
        消失，而不会回退到剩余运行中的最佳者。排除通常用于退役，而退役版本恰好可能拥有最高覆盖率。
    """
    if isinstance(families, str):
        families = [families]
    cs_list = case_studies or CASE_STUDY_IDS
    excluded = list(exclude_prediction_hashes) if exclude_prediction_hashes is not None else None
    excluded_json = json.dumps(excluded) if excluded else None

    frames = []
    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            continue

        family_clause = ""
        params: list = []
        if families:
            placeholders = ",".join("?" * len(families))
            family_clause = f"AND t.family IN ({placeholders})"
            params.extend(families)

        params.append(split)

        # 日频不确定性回填之前创建的注册表完全没有 ``ic_mean_daily`` 列，因此引用前先检查。
        with closing(sqlite3.connect(str(db_path))) as probe_con:
            pm_cols = {row[1] for row in probe_con.execute("PRAGMA table_info(prediction_metrics)")}
        ic_expr = (
            "COALESCE(pm.ic_mean_daily, pm.ic_mean)" if "ic_mean_daily" in pm_cols else "pm.ic_mean"
        )
        # 回填之前的注册表没有覆盖率列；回填中途创建的注册表虽然有该列，内容却为空。这两种情况下都
        # 无法证明各行覆盖了相同的决策日；若不加保护，下方条件会返回空结果，而不是不设保护地返回
        # 全部结果。检查是否存在可用值，而不只是列是否存在，并逐行报告发生的是哪种情况：这样既不会
        # 因旧注册表直接失败，也不会让调用方误以为执行了实际上并未运行的保护检查。
        coverage_usable = False
        if "ic_n_days" in pm_cols:
            with closing(sqlite3.connect(str(db_path))) as probe_con:
                coverage_usable = (
                    probe_con.execute(
                        "SELECT 1 FROM prediction_metrics WHERE ic_n_days IS NOT NULL LIMIT 1"
                    ).fetchone()
                    is not None
                )
        coverage_enforced = require_full_coverage and coverage_usable
        # 排除条件并入覆盖率子查询所用的总体，而不是在子查询结果上应用。覆盖界线是该总体的 MAX；
        # 若排除行仍留在总体中，它就可能设定一个调用方所需结果均无法达到的阈值。
        coverage_population = (
            "SELECT prediction_hash FROM prediction_sets "
            "WHERE prediction_hash NOT IN (SELECT value FROM json_each(?))"
            if excluded_json
            else None
        )
        coverage_clause = (
            full_coverage_prediction_sql("p", "t", "pm", population_subquery=coverage_population)
            if coverage_enforced
            else ""
        )
        # 按下方 SQL 片段出现的顺序绑定参数：先绑定覆盖率子查询参数，再绑定外层排除参数。
        if coverage_clause and excluded_json:
            params.append(excluded_json)
        exclusion_clause = ""
        if excluded_json:
            exclusion_clause = "AND p.prediction_hash NOT IN (SELECT value FROM json_each(?))"
            params.append(excluded_json)
        # 上方探测会兼容缺少该列的旧注册表；若仍选择该列，旧注册表就会报 `no such column`。
        n_days_expr = "pm.ic_n_days" if "ic_n_days" in pm_cols else "NULL"

        sql = f"""
            SELECT
                t.family,
                t.config_name,
                t.label,
                p.split,
                p.checkpoint_value,
                p.prediction_hash,
                -- Daily-pooled IC is the statistic the HAC interval, `13_model_analysis`,
                -- and the book's Table 14.3 all report; `ic_mean` is the legacy fold-mean
                -- kept only as a fallback for rows predating the daily backfill. Ranking on
                -- the legacy column while quoting the daily interval mixes two statistics.
                {ic_expr} AS ic_mean,
                pm.ic_std,
                {n_days_expr} AS ic_n_days
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE 1=1 {family_clause}
              AND p.split = ?
              {degenerate_prediction_sql("p.prediction_hash")}
              {coverage_clause}
              {exclusion_clause}
            ORDER BY ic_mean DESC NULLS LAST, p.prediction_hash ASC
        """
        df = _query(db_path, sql, tuple(params))
        if len(df) > 0:
            # 将列转换为预期类型（处理空聚合产生的 Null 类型列）
            col_types = {"checkpoint_value": pl.Int64, "ic_mean": pl.Float64, "ic_std": pl.Float64}
            casts = [
                pl.col(c).cast(t, strict=False) for c, t in col_types.items() if c in df.columns
            ]
            if casts:
                df = df.with_columns(casts)
            frames.append(
                df.with_columns(
                    pl.lit(cs_id).alias("case_study"),
                    pl.lit(coverage_enforced).alias("coverage_enforced"),
                )
            )

    if not frames:
        return pl.DataFrame(schema=MODEL_IC_SCHEMA)
    return pl.concat(frames, how="diagonal")


def load_classification_metrics(
    families: list[str] | str | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
) -> pl.DataFrame:
    """从注册表中加载分类指标（AUC-ROC、准确率等）。

    ``auc`` 是横截面 AUC——在每个日期内计算后再取平均，口径与 IC 相同，也是行排序所依据的指标。
    ``auc_roc`` 保持原值并与其并列返回：它将一折内所有 ``(entity, date)`` 行合并后计算单个 ROC，
    因而模型也会因基准率随时间变化而得分提高。在月度横截面接近平衡的
    ``us_firm_characteristics`` 中，两者相差 0.0002；在 ``sp500_equity_option_analytics`` 中则
    出现分歧，汇总 AUC 为 0.5308，横截面 AUC 为 0.5063。按汇总值排名，部分排名依据的是日历时间。

    未计算横截面 AUC 时，``auc`` 为空；这可能是注册表写入早于该指标，也可能是该行横截面过稀，
    无法计算平均值。绝不会用 ``auc_roc`` 填入空值，否则读者无法判断该行实际携带哪种指标，
    排序时也会将不同口径混在一起。``auc`` 为空的行排在最后，这些行之间再按 ``auc_roc`` 排序。

    返回包含以下列的 DataFrame：
        case_study, family, config_name, label, split,
        ic_mean, auc, auc_roc, accuracy, balanced_accuracy, log_loss, brier_score, auc_pr
    """
    if isinstance(families, str):
        families = [families]
    cs_list = case_studies or CASE_STUDY_IDS

    frames = []
    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            continue

        family_clause = ""
        params: list = []
        if families:
            placeholders = ",".join("?" * len(families))
            family_clause = f"AND t.family IN ({placeholders})"
            params.extend(families)

        params.append(split)

        # `auc` 要么是横截面值，要么为空。若某行没有横截面 AUC，就不能用汇总值代替，因为会产生
        # NULL 的两种情况无法从该列本身区分：指标存在之前写入的注册表（打开注册表时
        # `_declare_uncertainty_columns` 会通过 ALTER 为每个注册表添加该列，因此列存在但为空），以及
        # 当前横截面过稀、无法计算平均值的行。汇总值会原样作为 `auc_roc` 返回，调用方可通过准确名称
        # 选择使用它。
        has_daily = _has_column(db_path, "prediction_metrics", "auc_mean_daily")
        auc_select = ("pm.auc_mean_daily" if has_daily else "NULL") + " AS auc"
        # 使用两个排序键，这样即使某注册表完全没有横截面 AUC，也能得到确定顺序，而不是按全 NULL 列
        # 任意排序。
        auc_order = "pm.auc_mean_daily DESC NULLS LAST, pm.auc_roc" if has_daily else "pm.auc_roc"

        sql = f"""
            SELECT
                t.family,
                t.config_name,
                t.label,
                p.split,
                pm.ic_mean,
                {auc_select},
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
            ORDER BY {auc_order} DESC NULLS LAST
        """
        df = _query(db_path, sql, tuple(params))
        if len(df) > 0:
            # 对于不计算这些指标的注册表，相应列会全为空，polars 读回时 dtype 为 Null：没有任何折能给出
            # 有效横截面 IC 时的 `ic_mean`；没有任何横截面 AUC 时的 `auc`；以及多分类行从不输出的
            # `auc_pr` / `log_loss` / `brier_score`。下方会合并多个注册表；若一个列返回 Null、另一个
            # 返回 Float64，合并就会报错而不是自动拓宽。显式转换而不是放宽合并，也能在所有注册表的
            # 对应列均为空时维持返回 schema 不变。
            frames.append(
                df.with_columns(
                    *(
                        pl.col(column).cast(pl.Float64, strict=False)
                        for column in (
                            "ic_mean",
                            "auc",
                            "auc_roc",
                            "accuracy",
                            "balanced_accuracy",
                            "log_loss",
                            "brier_score",
                            "auc_pr",
                        )
                    ),
                    pl.lit(cs_id).alias("case_study"),
                )
            )

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal")


def load_best_ic_per_family(
    families: list[str] | None = None,
    *,
    split: str = "validation",
    case_studies: list[str] | None = None,
    use_primary_label: bool = True,
    exclude_prediction_hashes: Iterable[str] | None = None,
) -> pl.DataFrame:
    """返回各案例研究中每个家族 IC 最高的行（每个 family-case_study 组合一行）。

    结果按 ``load_model_ic`` 的规则限制为预测集覆盖率最高的行，因此参与比较的结果基于相同决策日
    评分。若分数完全相同，则按 ``prediction_hash`` 决胜，同一注册表在不同环境中都会返回同一行。

    **这是诊断视图，不用于筛选。** 流程不会根据 IC 排名做选择；配置由验证集回测 Sharpe 决定。若调用
    方只展示某家族的最高分，用法正确；若据此决定交易或拟合哪个配置，则用法不正确。

    返回字段包括 case_study、display_name、family、config_name、label、ic_mean、ic_n_days，以及
    源数据包含时的 ``prediction_hash``。覆盖率界线按家族分别确定，因此调用方可通过 ``ic_n_days``
    确认不同家族的结果是否基于相同**天数**评分；``prediction_hash`` 可用于加载并确认是否为完全相同
    的日期。

    ``exclude_prediction_hashes`` 会转交给 :func:`load_model_ic`，后者在计算覆盖率界线时和最终行
    筛选时都会应用排除规则。这两个位置都很重要，调用方无法事后补做：覆盖率界线是群体最大值；
    若被排除的行拥有最高 ``ic_n_days``，该家族剩余的行都会被移除。本函数每个家族只返回一行，因此
    在结果上再过滤会直接删除被排除行的家族，而不是回退到第二名。无论哪种情况，按名称查找该家族
    的调用方都会报错。目录不记录 lineage，因此通常是因版本退役而排除；而退役版本恰好可能拥有
    较高覆盖率。
    """
    all_ic = load_model_ic(
        families,
        split=split,
        case_studies=case_studies,
        exclude_prediction_hashes=exclude_prediction_hashes,
    )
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

    tie_break = ["prediction_hash"] if "prediction_hash" in all_ic.columns else []
    best = (
        all_ic.sort(
            ["ic_mean", *tie_break],
            descending=[True, *[False] * len(tie_break)],
            nulls_last=True,
        )
        .group_by(["case_study", "family"])
        .first()
        .select(
            "case_study",
            "family",
            "config_name",
            "label",
            "ic_mean",
            "ic_n_days",
            *(["prediction_hash"] if "prediction_hash" in all_ic.columns else []),
        )
    )

    # 添加显示名称
    name_rows = [{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()]
    name_df = pl.DataFrame(name_rows)
    best = best.join(name_df, on="case_study", how="left")

    return best.sort(["case_study", "family"])


# ---------------------------------------------------------------------------
# 回测查询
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
    """加载各案例研究在某个流程阶段的回测结果。

    返回包含以下列的 DataFrame：
        case_study, display_name, backtest_hash, prediction_hash,
        family, config_name, label, spec_json,
        并为每个指标额外包含一列（sharpe、sortino 等）

    Parameters
    ----------
    chapter : str
        旧版章节标签（例如 "ch16"），会自动映射为流程阶段。
    stage : str, optional
        要筛选的流程阶段；优先于 chapter 映射。
    case_studies : list of str, optional
        要查询的案例研究。None 表示全部。
    metrics : list of str, optional
        要透视的指标。None 表示全部可用指标。
    """
    cs_list = case_studies or CASE_STUDY_IDS
    resolved_stage = stage or _CHAPTER_TO_STAGE.get(chapter, chapter)

    frames = []
    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            continue

        # 优先使用 stage 列；对尚未迁移的数据库回退到 spec_json LIKE 查询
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

    # 筛选所需指标（仅选择对应列）
    if metrics:
        # 保留元数据列和所需指标列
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

    # 删除 bm.* 联接产生的内部列
    drop_cols = [c for c in ["computed_at"] if c in result.columns]
    if drop_cols:
        result = result.drop(drop_cols)

    # 添加显示名称
    name_rows = [{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()]
    name_df = pl.DataFrame(name_rows)
    result = result.join(name_df, on="case_study", how="left")

    return result


# ---------------------------------------------------------------------------
# Spec 解析辅助函数
# ---------------------------------------------------------------------------


def parse_backtest_spec(spec_json: str) -> dict:
    """将回测 spec_json 字符串解析为字典。"""
    return json.loads(spec_json)


def extract_cost_bps(spec_json: str) -> float:
    """从回测 spec 中提取总成本（佣金 + 滑点），单位为 bps。"""
    spec = parse_backtest_spec(spec_json)
    costs = cost_view(spec)
    return float(costs.get("commission_bps", 0.0)) + float(costs.get("slippage_bps", 0.0))


def extract_allocator(spec_json: str) -> str:
    """从回测 spec 中提取资产配置方法。"""
    spec = parse_backtest_spec(spec_json)
    allocation = strategy_view(spec).get("allocation") or {}
    return allocation.get("method", "unknown")


def is_unallocated(spec_json: str) -> bool:
    """判断回测是否没有执行资产配置，因此权重直接来自信号。

    这是等权基线，记录在信号阶段，而非资产配置器中。``equal_weight`` 让每个案例研究的配置器菜单
    都遵循“等权本身就是基线”的原则；将其列为备选方案，会让基线与自身竞争
    （见 ``reference/CASE_STUDY_PIPELINE.md`` 第 4 节）。因此，筛选 ``equal_weight`` 配置器不会匹配
    任何行：截至 2026-09-18，九个注册表在 ``stage='allocation'`` 下均没有这类记录。

    两种写法表达同一策略，都会被计入。当前信号阶段记录使用 ``signal.method = 'equal_weight_top_k'``，
    且完全没有资产配置区块；``extract_allocator`` 会将其报告为 ``"unknown"``，因为它无法判断区块
    缺失还是方法未识别。旧记录中有 30 条来自 ``nasdaq100_microstructure``，写法是
    ``allocation.method = 'equal_weight'``。
    """
    allocation = strategy_view(parse_backtest_spec(spec_json)).get("allocation") or {}
    return allocation.get("method") in (None, "equal_weight")


def _strategy_signature(spec_json: str) -> str:
    """回测信号和配置的身份标识，不含成本。

    成本扫描固定策略，只改变佣金和滑点，因此同一承载策略的每个成本网格运行共享此签名。一个训练
    哈希可能对应多个承载策略（例如只有信号的等权序列与资产配置序列）；按签名匹配可选中实际部署
    的承载策略，而不是其同源项。
    """
    sv = strategy_view(parse_backtest_spec(spec_json))
    return json.dumps([sv.get("signal"), sv.get("allocation")], sort_keys=True)


@dataclass(frozen=True)
class CarrierCostCurves:
    """跨案例研究图表可绘制的成本曲线，以及其他案例为何缺失。

    ``curves`` 每个 (case study, cost level) 组合包含一行整洁记录。``exclusions`` 每个未生成曲线的案
    例研究包含一行，并在 ``reason`` 中说明排除检查，在 ``detail`` 中给出该检查的计数。

    两者一并返回，因为跨案例研究图表若静默遗漏案例，就无法正确解读：``20_strategy_synthesis/06_cost_survival``
    曾因三种不同原因缺少三个案例研究；过去必须为每个案例手写注册表查询，才能查明其具体原因。加载
    器本来就知道这些信息，只是此前丢弃了结果。
    """

    curves: pl.DataFrame
    exclusions: pl.DataFrame

    def exclusion_lines(self) -> list[str]:
        """为每个未生成曲线的案例研究生成一行，可直接打印或用于抛出异常。

        即使调用方一条曲线也没有，这里仍会返回这些原因，它们就是诊断结果：全新克隆若没有注册表，则
        所有案例研究都会被排除；若只报告“未找到内容”，就会把加载器已经回答的问题重新推给读者。
        """
        return [
            f"  no curve for {row['display_name']}: {row['reason']} - {row['detail']}"
            for row in self.exclusions.iter_rows(named=True)
        ]


_EXCLUSION_SCHEMA = {
    "case_study": pl.Utf8,
    "display_name": pl.Utf8,
    "reason": pl.Utf8,
    "detail": pl.Utf8,
}


def load_carrier_cost_curves(case_studies: list[str] | None = None) -> CarrierCostCurves:
    """计算各案例研究**已部署承载策略**的成本敏感性曲线。

    每个案例研究的承载策略均为信号、资产配置和风险覆盖阶段中验证集 Sharpe 最高的配置，由
    ``resolve_canonical_rank1_lineage`` 解析，不设例外。成本扫描（Ch18）固定该承载策略的信号和配置，
    只改变佣金与滑点。因此，这里计算的盈亏平衡点反映的是已部署承载策略自身的成本承受能力，而
    不是零成本时恰好最优的资产配置器（它未必就是已部署策略）。按承载策略的精确签名匹配结果，
    因而会排除共享训练哈希的同源序列（例如只有信号的等权运行）。

    过去会对 ``nasdaq100_microstructure`` 特判，手工粘贴两个哈希；当时认为它已部署的是一个筛选
    后的 12-gbm 均值预测集成模型，而解析器无法识别这个承载策略。该做法的两个前提后来都失效。
    2026-09-05 注册表重置替换了 lineage，原训练哈希已无法匹配任何行；此外，
    ``family == "ensemble"`` 条件于 2026-09-14 从该案例研究的等级固定表中移除（见
    ``paired_metrics.RUNG_PINS``）。因此，现在发布的承载策略正是解析器返回的配置——
    ``gbm/default_multiclass``，标签为 ``fwd_dir_15m``。这是
    ``nasdaq100_microstructure/20_strategy_analysis`` 发布的配置，也是唯一留出集运行使用的配置。
    粘贴的哈希标识的是某条来源链，而非规则，因此下次重建就会失效；解析器每次都会重新读取。

    返回 :class:`CarrierCostCurves`。其中 ``curves`` 数据帧包含验证拆分的
    ``[case_study, display_name, cadence, label, allocator, cost_bps, sharpe,
    total_return, max_drawdown]``，
    并在每个案例研究内部按 ``cost_bps`` 排序；``exclusions`` 数据帧说明哪些检查排除了未出现在曲线
    数据帧中的案例研究。
    """
    # 延迟导入以避免模块加载循环（strategy_analysis 依赖较重）。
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
    excluded: list[dict[str, str]] = []

    def drop(cs_id: str, reason: str, detail: str) -> None:
        excluded.append(
            {
                "case_study": cs_id,
                "display_name": SHORT_NAMES.get(cs_id, cs_id),
                "reason": reason,
                "detail": detail,
            }
        )

    for cs_id in cs_list:
        db_path = registry_path(cs_id)
        if not db_path.exists():
            drop(cs_id, "no registry", f"{db_path} does not exist")
            continue

        # 解析已部署承载策略的训练哈希及其策略 spec。
        try:
            lin = resolve_canonical_rank1_lineage(cs_id)
        except Exception as exc:
            drop(cs_id, "carrier does not resolve", f"{type(exc).__name__}: {exc}")
            continue
        training_hash = lin.get("training_hash")
        spec_df = _query(
            db_path,
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
            (lin.get("val_backtest_hash"),),
        )
        if not training_hash or spec_df.is_empty():
            drop(
                cs_id,
                "carrier has no validation backtest row",
                f"resolved val_backtest_hash={lin.get('val_backtest_hash')!r}, "
                f"training_hash={training_hash!r}",
            )
            continue
        carrier_sig = _strategy_signature(spec_df["spec_json"][0])

        df = _query(db_path, cost_sql, (training_hash,))
        if df.is_empty():
            drop(
                cs_id,
                "no cost sweep on the carrier's lineage",
                f"0 validation cost_sensitivity backtests on training_hash={training_hash}, "
                f"carrier {lin.get('family')}/{lin.get('config_name')} on {lin.get('label')}",
            )
            continue
        swept = df.height
        df = df.with_columns(
            cost_bps=pl.col("spec_json").map_elements(extract_cost_bps, return_dtype=pl.Float64),
            allocator=pl.col("spec_json").map_elements(extract_allocator, return_dtype=pl.Utf8),
            signature=pl.col("spec_json").map_elements(_strategy_signature, return_dtype=pl.Utf8),
            case_study=pl.lit(cs_id),
        ).filter(pl.col("signature") == carrier_sig)
        if df.is_empty():
            drop(
                cs_id,
                "cost sweep is on a different strategy",
                f"{swept} cost_sensitivity backtests on training_hash={training_hash}, "
                f"none matching the carrier's strategy signature "
                f"({_signature_method(carrier_sig)})",
            )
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

    exclusions = pl.DataFrame(excluded, schema=_EXCLUSION_SCHEMA)
    if not frames:
        return CarrierCostCurves(pl.DataFrame(), exclusions)

    result = pl.concat(frames, how="diagonal_relaxed")
        # 按签名匹配的承载策略每个成本水平应只有一行；若仍有重复，则按确定性规则保留 Sharpe 最高者。
    result = result.sort(["case_study", "cost_bps", "sharpe"]).unique(
        subset=["case_study", "cost_bps"], keep="last", maintain_order=True
    )
    name_df = pl.DataFrame([{"case_study": k, "display_name": v} for k, v in SHORT_NAMES.items()])
    curves = (
        result.join(name_df, on="case_study", how="left")
        .with_columns(cadence=pl.col("case_study").replace(CADENCE_MAP))
        .sort("case_study", "cost_bps")
    )
    return CarrierCostCurves(curves, exclusions)


def _signature_method(signature: str) -> str:
    """返回策略签名对应的交易方案，用于生成单行排除原因。"""
    signal, allocation = json.loads(signature)
    method = (signal or {}).get("method") or "unknown"
    allocator = (allocation or {}).get("method")
    return f"{method} + {allocator}" if allocator else method


# 已弃用的私有别名。有三十个笔记本单元导入这些以下划线开头的名称，因此它们看起来像私有接口；实际
# 上每个都是跨模块接口，现在均已公开。这些别名会在各笔记本改为使用公开名称并重新执行前继续兼容
# 调用方；最后一个调用方迁移后即可删除。
_registry_path = registry_path


def triage_ledger_path(case_study: str) -> Path:
    """返回某案例研究 stage-05 分诊台账的实际路径。

    ``05_evaluation`` 通过 ``get_case_study_dir`` 写入台账；该函数会遵循 ``ML4T_OUTPUT_DIR``。若读取方
    转而从 ``REPO_ROOT`` 拼接同一路径，只要设置了此环境变量（所有 CI 任务都会设置），读取位置就会
    偏离。测试夹具会将文件写入 ``/tmp/ml4t-test-output/<cs>/evaluation/triage_ledger.parquet``，读取
    方却在代码检出目录下查找，因而找不到并报告台账缺失。尽管 ``ml4t/third-edition-test-data`` 中
    的九份台账都存在，``ch18-20`` 仍曾因此失败。

    由同一个函数提供路径，避免写入方和读取方再次出现路径漂移。
    """
    return get_case_study_dir(case_study, create=False) / "evaluation" / "triage_ledger.parquet"


def load_triage_ledger(case_study: str) -> pl.DataFrame | None:
    """读取某案例研究的分诊台账；若该阶段尚未运行，则返回 None。"""
    path = triage_ledger_path(case_study)
    if not path.exists():
        return None
    return pl.read_parquet(path).with_columns(case_study=pl.lit(case_study))
