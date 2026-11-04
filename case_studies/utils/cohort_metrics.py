"""计算并登记各案例研究的 ``cohort_metrics`` 选择偏差表。

这是仓库内的 cohort 选择偏差计算实现，由策略分析笔记本（``NN_strategy_analysis.py``）
调用，因此从未运行第 20 章的读者也能得到已填充的 ``cohort_metrics`` 表。该实现从
``agents/scripts/backfill_cohort_metrics.py``（引擎重跑后的回填脚本）原样迁入；唯一
变化是，每个 cohort 改由 :func:`case_studies.utils.registry.register_cohort_metrics`
写入，而非内联 upsert。

对于每个案例研究，该表会为每个 cohort 记录：

* Raw-K、MP-K、ER-K DSR（含 p 值、expected_max_sharpe、min_trl_periods）
* 有效试验次数（n_trials_effective_mp / _er）
* Rademacher 调整后的 Sharpe 领先者上界及复杂度
* 相对于 ``STAGE_BASELINE`` 的 White Reality Check
* 基于逐折 Sharpe 矩阵，通过 CSCV 计算的 PBO
* 领先者的 Sharpe / Sortino / MinTRL

计算三种粒度的 cohort：按模型族、按 (stage, label) 以及按标签。设计理由见
``~/ml4t/agents/memory/UNCERTAINTY_ARCHITECTURE.md``。

``universe_filter`` 参数会将 cohort 限定在 ``signal.universe_filter`` 等于指定值的
回测上。对 ``nasdaq100_microstructure`` 而言，这是关键约束：其筛选出的
``causal_top50`` carrier 不应因选择偏差统计量 K 中成千上万条已失效的全标的池记录
而被稀释。"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path

import numpy as np
import polars as pl

from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    full_coverage_prediction_sql,
)
from case_studies.utils.registry import register_cohort_metrics
from case_studies.utils.registry.store import _case_dir, _utc_now
from case_studies.utils.uncertainty import (
    STAGE_BASELINE,
    STAGE_SEQUENCE,
    EntireRegistry,
    PredictionScope,
    compute_cohort_metrics,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)

logger = logging.getLogger("cohort_metrics")

# 统计 cohort 试验次数时，必须排除在任一折中出现恒定预测（NULL-IC）的预测集；
# 退化的 L1/EN 配置不构成有效试验。该筛选子句的唯一真实来源位于
# notebook_contracts。
_DEGENERATE_CLAUSE = degenerate_prediction_sql("ps.prediction_hash")

# 可选的限定范围：设置后，三个 cohort 列表函数还会要求回测信号阶段的
# universe_filter 等于此值。
_UNIVERSE_FILTER_CLAUSE = "json_extract(br.spec_json, '$.strategy.signal.universe_filter') = ?"

# 可选地限定为调用方正在报告的总体。cohort 表示“尝试了多少种变体”，因此若保留已
# 退役的代际，就会抬高 K，甚至使其成为 cohort 领先者；之后还会针对调用方已排除的
# 变体计算校正。若没有此项限定，笔记本发现 cohort 记录过期并请求重建后，写回的仍是
# 同一批记录。
_LIVE_POPULATION_CLAUSE = " AND ps.prediction_hash IN (SELECT value FROM json_each(?))"


def _registry_db(cs: str) -> Path:
    return _case_dir(cs) / "run_log" / "registry.db"


def _equal_weight_benchmark_hash(db: sqlite3.Connection, label: str) -> str | None:
    """查找此标签的等权基准 backtest_hash。

    使用的启发式条件：stage='signal'、family='benchmark'、配置方法为 equal_weight，
    且标签匹配。若无此项，则回退到第一条信号阶段的等权记录。
    """
    rows = db.execute(
        """
        SELECT br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        WHERE br.stage = 'signal' AND tr.label = ?
          AND (tr.family = 'benchmark' OR tr.family = 'equal_weight')
        LIMIT 1
        """,
        (label,),
    ).fetchall()
    if rows:
        return rows[0][0]
    return None


def _stage_leader_hash(db: sqlite3.Connection, stage: str, label: str) -> str | None:
    """查找指定阶段和标签下 Sharpe 最高的回测。"""
    row = db.execute(
        f"""
        SELECT br.backtest_hash
        FROM backtest_runs br
        JOIN backtest_metrics bm ON br.backtest_hash=bm.backtest_hash
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE br.stage = ? AND tr.label = ? AND bm.sharpe IS NOT NULL
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        ORDER BY bm.sharpe DESC LIMIT 1
        """,
        (stage, label),
    ).fetchone()
    return row[0] if row else None


def _resolve_baseline_hash(db: sqlite3.Connection, stage: str, label: str) -> str | None:
    """查找最近的、具有记录的前序阶段中的领先者，或等权基准。

    任意 ``<stage>_leader`` 类型都会按名称解析，而非依赖硬编码列表，因此在
    :data:`STAGE_SEQUENCE` 中新增或重排阶段时，不会导致此函数悄然返回 ``None``。
    若指定阶段没有该标签的回测（例如案例研究尚未运行风险阶段），搜索会沿
    :data:`STAGE_SEQUENCE` 回溯，最终退回等权基准。
    """
    kind = STAGE_BASELINE.get(stage, "equal_weight")
    if kind == "equal_weight":
        return _equal_weight_benchmark_hash(db, label)
    if not kind.endswith("_leader"):
        return None
    candidate = kind[: -len("_leader")]
    while candidate in STAGE_SEQUENCE:
        leader = _stage_leader_hash(db, candidate, label)
        if leader is not None:
            return leader
        idx = STAGE_SEQUENCE.index(candidate)
        if idx == 0:
            break
        candidate = STAGE_SEQUENCE[idx - 1]
    return _equal_weight_benchmark_hash(db, label)


def _per_fold_sharpe_by_variant(db: sqlite3.Connection, hashes: list[str]) -> dict[str, np.ndarray]:
    """为每个变体返回逐折 Sharpe 数组，缺失折填为 NaN。

    若没有记录任何折行，则舍弃该变体。任一变体中出现的折都会纳入规范折索引；
    缺失的折项填为 NaN。
    """
    if not hashes:
        return {}
    rows = db.execute(
        f"""
        SELECT backtest_hash, fold_id, sharpe
        FROM backtest_fold_metrics
        WHERE backtest_hash IN ({",".join("?" * len(hashes))})
              AND sharpe IS NOT NULL
        """,
        hashes,
    ).fetchall()
    by_variant: dict[str, dict[int, float]] = {}
    for h, fid, sh in rows:
        by_variant.setdefault(h, {})[int(fid)] = float(sh)
    if not by_variant:
        return {}
    all_folds = sorted({fid for fmap in by_variant.values() for fid in fmap})
    out = {}
    for h, fmap in by_variant.items():
        out[h] = np.array([fmap.get(f, np.nan) for f in all_folds], dtype=np.float64)
    return out


def _list_family_cohorts(
    db: sqlite3.Connection,
    universe_filter: str | None = None,
    prediction_hashes: list[str] | None = None,
) -> list[tuple[str, str, str, list[str]]]:
    """返回每个按模型族分组的 cohort：[(stage, label, family, [hash, ...])]。

    仅限 ``split='validation'`` 的行：cohort 选择偏差是在验证期上测量，而不是在
    holdout 上测量。对于 holdout 窗口与验证窗口完全不相交的案例，若包含 holdout
    回测，会污染内连接对齐结果。
    """
    extra = f" AND {_UNIVERSE_FILTER_CLAUSE}" if universe_filter else ""
    params = (universe_filter,) if universe_filter else ()
    extra += _LIVE_POPULATION_CLAUSE if prediction_hashes is not None else ""
    params += (json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()
    rows = db.execute(
        f"""
        SELECT br.stage, tr.label, tr.family, br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE ps.split = 'validation'{extra}{_DEGENERATE_CLAUSE}
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        """,
        params,
    ).fetchall()
    cohorts: dict[tuple[str, str, str], list[str]] = {}
    for stage, label, family, h in rows:
        cohorts.setdefault((stage or "signal", label, family), []).append(h)
    return [(s, l, f, hs) for (s, l, f), hs in cohorts.items() if len(hs) >= 2]


def _list_stagelabel_cohorts(
    db: sqlite3.Connection,
    universe_filter: str | None = None,
    prediction_hashes: list[str] | None = None,
) -> list[tuple[str, str, list[str]]]:
    """与 ``_list_family_cohorts`` 相同：只使用 validation 划分。"""
    extra = f" AND {_UNIVERSE_FILTER_CLAUSE}" if universe_filter else ""
    params = (universe_filter,) if universe_filter else ()
    extra += _LIVE_POPULATION_CLAUSE if prediction_hashes is not None else ""
    params += (json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()
    rows = db.execute(
        f"""
        SELECT br.stage, tr.label, br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE ps.split = 'validation'{extra}{_DEGENERATE_CLAUSE}
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        """,
        params,
    ).fetchall()
    cohorts: dict[tuple[str, str], list[str]] = {}
    for stage, label, h in rows:
        cohorts.setdefault((stage or "signal", label), []).append(h)
    return [(s, l, hs) for (s, l), hs in cohorts.items() if len(hs) >= 2]


def _list_label_cohorts(
    db: sqlite3.Connection,
    universe_filter: str | None = None,
    prediction_hashes: list[str] | None = None,
) -> list[tuple[str, list[str]]]:
    # 排除 cost_sensitivity：这些记录是在固定策略规格上进行的扰动分析，并非替代策略。
    # 它们不得抬高选择偏差指标 K；相应的 rank-1 规则见 ``strategy_analysis.SELECTION_STAGES``。
    # 与 ``_list_family_cohorts`` 相同，仅限 validation 划分。
    extra = f" AND {_UNIVERSE_FILTER_CLAUSE}" if universe_filter else ""
    params = (universe_filter,) if universe_filter else ()
    extra += _LIVE_POPULATION_CLAUSE if prediction_hashes is not None else ""
    params += (json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()
    rows = db.execute(
        f"""
        SELECT tr.label, br.backtest_hash
        FROM backtest_runs br
        JOIN prediction_sets ps ON br.prediction_hash=ps.prediction_hash
        JOIN training_runs tr ON tr.training_hash=ps.training_hash
        JOIN prediction_metrics pm ON pm.prediction_hash=ps.prediction_hash
        WHERE COALESCE(br.stage, 'signal') != 'cost_sensitivity'
          AND ps.split = 'validation'{extra}{_DEGENERATE_CLAUSE}
          {full_coverage_prediction_sql("ps", "tr", "pm")}
        """,
        params,
    ).fetchall()
    cohorts: dict[str, list[str]] = {}
    for label, h in rows:
        cohorts.setdefault(label, []).append(h)
    return [(l, hs) for l, hs in cohorts.items() if len(hs) >= 2]


def process_cohort(
    cs: str,
    db: sqlite3.Connection,
    *,
    cohort_type: str,
    stage: str | None,
    label: str,
    family: str | None,
    member_hashes: list[str],
    ppy: float,
) -> tuple[dict | None, str]:
    """计算一个 cohort，并返回 ``(cohort_row_or_None, message)``。

    成功时，第一个元素是可传给 :func:`register_cohort_metrics` 的字典
    ``{cohort_type, stage, label, family, metrics}``；跳过时则返回 ``None``
   （例如，含收益数据的变体少于两个、计算结果为空等）。
    """
    returns_by_hash: dict[str, pl.DataFrame] = {}
    for h in member_hashes:
        frame = load_daily_returns_with_timestamp(cs, h)
        if frame is not None and frame.height >= 4:
            returns_by_hash[h] = frame
    if len(returns_by_hash) < 2:
        return None, f"only {len(returns_by_hash)} variant(s) with returns"

    # 查询 Reality Check 的基准
    baseline_stage = stage or ("signal" if cohort_type == "label" else None)
    baseline_hash = None
    if baseline_stage:
        baseline_hash = _resolve_baseline_hash(db, baseline_stage, label)
    baseline_frame = (
        load_daily_returns_with_timestamp(cs, baseline_hash)
        if baseline_hash and baseline_hash in returns_by_hash
        else load_daily_returns_with_timestamp(cs, baseline_hash)
        if baseline_hash
        else None
    )
    # 若基准本身位于 cohort 中，就将其从挑战者中移除，以避免自我引用。
    challengers = (
        {h: f for h, f in returns_by_hash.items() if h != baseline_hash}
        if baseline_hash
        else returns_by_hash
    )
    if len(challengers) < 2:
        challengers = returns_by_hash  # 移除基准会使 cohort 规模不足

    # 计算 PBO 所需的逐折 Sharpe（仅对模型族 cohort 有意义）。
    # 字典键必须是 backtest_hash；compute_cohort_metrics 的 leader_hash 外键约定要求如此。
    fold_returns_by_hash: dict[str, np.ndarray] | None = None
    if cohort_type == "family":
        fold_returns_by_hash = _per_fold_sharpe_by_variant(db, list(challengers.keys()))
        if len(fold_returns_by_hash) < 2:
            fold_returns_by_hash = None

    baseline_arr_for_rc = None
    if baseline_frame is not None:
        baseline_arr_for_rc = baseline_frame.select(pl.col("ret")).to_numpy().ravel()

    metrics = compute_cohort_metrics(
        challengers,
        periods_per_year=ppy,
        baseline_returns=baseline_arr_for_rc,
        fold_returns_by_hash=fold_returns_by_hash,
    )
    if not metrics:
        return None, "compute_cohort_metrics returned empty"

    metrics["computed_at"] = _utc_now()
    leader_hash_short = str(metrics.get("leader_hash", ""))[:8]
    k_total = metrics.get("k_variants", "")
    k_mp = metrics.get("n_trials_effective_mp", "-")
    k_er = metrics.get("n_trials_effective_er", "-")
    dsr_er = metrics.get("dsr_er", "-")
    cohort_row = {
        "cohort_type": cohort_type,
        "stage": stage,
        "label": label,
        "family": family,
        "metrics": metrics,
    }
    return cohort_row, (
        f"leader={leader_hash_short} K={k_total} K_eff_mp={k_mp} K_eff_er={k_er} dsr_er={dsr_er}"
    )


def compute_and_register(
    cs: str,
    *,
    universe_filter: str | None = None,
    verbose: bool = True,
    case_dir: Path | None = None,
    prediction_hashes: PredictionScope,
) -> dict[str, int]:
    """计算 ``cs`` 的所有 cohort，并将其写入 ``cohort_metrics``。

    在案例研究注册表上计算三种粒度（family、stagelabel、label），然后通过一次
    :func:`register_cohort_metrics` 调用写入所有计算结果（该函数还会清理领先者已
    无法关联到 ``backtest_runs`` 行的 cohort 记录）。

    返回按粒度计数的字典，例如 ``{"family": 6, "stagelabel": 4, "label": 2,
    "errors": 0, "dangling_pruned": 0}``。

    ``prediction_hashes`` 会将所有 cohort 限定为该总体，因此调用方报告当前总体时，
    校正会基于该总体计算，而非整个注册表；``ENTIRE_REGISTRY`` 则请求读取整个注册表。

    该参数没有默认值。K 是下方 deflated Sharpe 所校正的试验次数，因此此参数决定
    发布数值所涵盖的范围。默认采用最宽范围会导致调用方漏传该参数，代码仍可通过
    类型检查并正常运行，却会基于调用方未报告的多个代际生成看似合理的 K。见
    ``uncertainty.ENTIRE_REGISTRY``。
    """
    db_path = (case_dir / "run_log" / "registry.db") if case_dir else _registry_db(cs)
    if not db_path.exists():
        logger.warning("no registry for %s", cs)
        return {"family": 0, "stagelabel": 0, "label": 0, "errors": 0, "dangling_pruned": 0}

    live = None if isinstance(prediction_hashes, EntireRegistry) else list(prediction_hashes)
    counts = {"family": 0, "stagelabel": 0, "label": 0, "errors": 0}
    ppy = periods_per_year_from_setup(cs)
    cohort_rows: list[dict] = []

    db = sqlite3.connect(str(db_path), timeout=120.0)
    db.execute("PRAGMA busy_timeout = 60000;")
    try:
        if verbose:
            print(f"[cohort_metrics] {cs} (ppy={ppy})", flush=True)
        for cohort_type, lister, builder in (
            (
                "family",
                _list_family_cohorts,
                lambda r: dict(stage=r[0], label=r[1], family=r[2], hashes=r[3]),
            ),
            (
                "stagelabel",
                _list_stagelabel_cohorts,
                lambda r: dict(stage=r[0], label=r[1], family=None, hashes=r[2]),
            ),
            (
                "label",
                _list_label_cohorts,
                lambda r: dict(stage=None, label=r[0], family=None, hashes=r[1]),
            ),
        ):
            cohorts = lister(db, universe_filter, live)
            if verbose:
                print(f"  {cohort_type}: {len(cohorts)} cohorts", flush=True)
            if universe_filter is not None and not cohorts:
                logger.warning(
                    "%s: universe_filter=%r yielded 0 %s cohorts "
                    "(filter likely does not apply to this case study)",
                    cs,
                    universe_filter,
                    cohort_type,
                )
            for i, raw in enumerate(cohorts, 1):
                c = builder(raw)
                t0 = time.time()
                try:
                    row, msg = process_cohort(
                        cs,
                        db,
                        cohort_type=cohort_type,
                        stage=c["stage"],
                        label=c["label"],
                        family=c["family"],
                        member_hashes=c["hashes"],
                        ppy=ppy,
                    )
                except Exception as exc:  # noqa: BLE001 — one cohort must not abort the rest
                    if verbose:
                        print(f"    [{i}/{len(cohorts)}] {cohort_type} ERROR: {exc}", flush=True)
                    counts["errors"] += 1
                    continue
                if row is not None:
                    cohort_rows.append(row)
                    counts[cohort_type] += 1
                    if verbose:
                        print(
                            f"    [{i}/{len(cohorts)}] {cohort_type} "
                            f"stage={c['stage']} label={c['label']} family={c['family']} "
                            f"{msg} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                elif verbose:
                    print(
                        f"    [{i}/{len(cohorts)}] {cohort_type} "
                        f"stage={c['stage']} label={c['label']} family={c['family']} "
                        f"SKIP: {msg}",
                        flush=True,
                    )
    finally:
        db.close()

    n_pruned = register_cohort_metrics(cs, cohort_rows, replace_all=True, case_dir=case_dir)
    counts["dangling_pruned"] = n_pruned
    if verbose:
        print(
            f"[cohort_metrics] {cs}: family={counts['family']} "
            f"stagelabel={counts['stagelabel']} label={counts['label']} "
            f"errors={counts['errors']} dangling_pruned={n_pruned}",
            flush=True,
        )
    return counts
