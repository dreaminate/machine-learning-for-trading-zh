"""面向读者的 registry 回测结果探索 API。

用法::

    from case_studies.utils.backtest_explorer import BacktestExplorer

    explorer = BacktestExplorer("etfs")
    explorer.summary()
    explorer.best(stage="signal", top_n=5)
    explorer.compare_allocators()
    explorer.inspect("backtest_hash_abc")
    explorer.progression("prediction_hash_xyz")
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from case_studies.utils.backtest_presets import cost_view, strategy_view
from case_studies.utils.notebook_contracts import excluded_family_sql, filter_active_model_rows

# Sentinel，用于区分“不筛选”和“匹配 exit_at_max_days IS NULL”。
_UNSET = object()

# BacktestExplorer.best() 输出的 canonical schema。用于构建 schema 稳定的空
# DataFrame，使下游 `.select("source", ...)` 显示“无匹配记录”，而不是抛出晦涩的
# ColumnNotFoundError。
_BEST_SCHEMA: dict[str, pl.DataType] = {
    "backtest_hash": pl.Utf8,
    "prediction_hash": pl.Utf8,
    "source": pl.Utf8,
    "family": pl.Utf8,
    "config_name": pl.Utf8,
    "label": pl.Utf8,
    "signal_method": pl.Utf8,
    "universe_filter": pl.Utf8,
    "exit_at_max_days": pl.Int64,
    "sharpe": pl.Float64,
    "cagr": pl.Float64,
    "max_drawdown": pl.Float64,
    "total_return": pl.Float64,
    "volatility": pl.Float64,
    "ic_mean": pl.Float64,
}

# ---------------------------------------------------------------------------
# 结果容器。
# ---------------------------------------------------------------------------


@dataclass
class BacktestDetail:
    """单次回测运行的完整详情。"""

    backtest_hash: str
    prediction_hash: str
    stage: str | None
    spec: dict
    metrics: dict[str, float]
    daily_returns_path: Path | None
    trades_path: Path | None
    weights_path: Path | None
    source: str | None = None


# ---------------------------------------------------------------------------
# Spec 字符串解析辅助函数。
# ---------------------------------------------------------------------------


def _parse_spec(spec_str: str | None) -> dict | None:
    """将 JSON spec 解析为字典；无法解析时返回 None。

    以下情况返回 None：
      1. ``spec_str is None`` (NULL in the registry)
      2. ``spec_str == ""``（空字符串）
      3. ``spec_str`` 是格式错误的 JSON，例如写入被截断
      4. 解析结果不是字典，例如 ``"42"`` → int、``"null"`` → None、
         ``"[1, 2]"`` → list；传给 ``strategy_view`` 或 ``cost_view`` 的调用方
         依赖字典形状输入

    不需要区分“无法解析”和“空字典”的调用方，可以使用 ``_parse_spec(s) or {}``
    保证得到字典。确实需要区分的调用方应显式检查 ``is None``。例如
    ``compare_allocators`` 对无法解析的行返回 "unknown"；若 spec 成功解析但缺少
    allocation method，则返回 "equal_weight"。

    本函数替代五处重复的解析与默认值处理逻辑。
    """
    if not spec_str:
        return None
    # 这里只捕获 JSONDecodeError，不捕获 TypeError。旧代码防御性地同时捕获两者，
    # 但 json.loads 只会对非字符串输入抛出 TypeError；``if not spec_str`` 守卫加上
    # str|None 类型标注，使类型正确的调用方不可能触发该异常。ruff 0.15 在 py314
    # target 下还会把 ``(A, B)`` tuple 形式改写为 Python 2 风格逗号形式，
    # 导致 Python 3.12 CI 失败。
    try:
        value = json.loads(spec_str)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# ---------------------------------------------------------------------------
# Explorer。
# ---------------------------------------------------------------------------


class BacktestExplorer:
    """查询回测结果的高层读取 API。

    全部数据从 ``registry.db`` 读取，不需要 JSON 文件。
    """

    def __init__(self, case_study: str, *, case_dir: Path | None = None):
        from utils.paths import get_case_study_dir

        self.case_study = case_study
        self.case_dir = case_dir or get_case_study_dir(case_study)
        self._db_path = self.case_dir / "run_log" / "registry.db"
        if not self._db_path.exists():
            raise FileNotFoundError(f"No registry.db found for '{case_study}' at {self._db_path}")

    # 辅助函数。

    def _query(self, sql: str, params: tuple = ()) -> pl.DataFrame:
        db = sqlite3.connect(str(self._db_path))
        db.row_factory = sqlite3.Row
        try:
            rows = db.execute(sql, params).fetchall()
            if not rows:
                return pl.DataFrame()
            return pl.DataFrame([dict(r) for r in rows])
        finally:
            db.close()

    def _backtest_dir(self, b_hash: str) -> Path:
        return self.case_dir / "run_log" / "backtest" / b_hash

    def _filter_active_models(self, df: pl.DataFrame) -> pl.DataFrame:
        return filter_active_model_rows(df, self.case_study)

    # -----------------------------------------------------------------
    # summary：已运行哪些回测？
    # -----------------------------------------------------------------

    def summary(self) -> dict[str, int]:
        """统计各阶段的回测运行数量。

        返回
        ----
        dict[str, int]
            例如 {"signal": 3336, "allocation": 329, ...}。
        """
        df = self._query(
            "SELECT stage, COUNT(*) AS n FROM backtest_runs GROUP BY stage ORDER BY n DESC"
        )
        if df.is_empty():
            return {}
        return dict(zip(df["stage"].to_list(), df["n"].to_list(), strict=False))

    # -----------------------------------------------------------------
    # best：指定阶段的最佳回测。
    # -----------------------------------------------------------------

    def best(
        self,
        stage: str = "signal",
        *,
        top_n: int = 10,
        metric: str = "sharpe",
    ) -> pl.DataFrame:
        """按 ``metric`` 排序，返回指定阶段的 Top-N 回测。

        返回
        ----
        pl.DataFrame
            列包括：backtest_hash, prediction_hash, source, family,
            config_name, label, signal_method, sharpe, cagr, max_drawdown,
            total_return, volatility, ic_mean。
        """
        df = self._query(
            f"""
            SELECT
                b.backtest_hash,
                b.prediction_hash,
                b.spec_json,
                b.stage,
                t.family,
                t.config_name,
                t.label,
                bm.sharpe,
                bm.cagr,
                bm.max_drawdown,
                bm.total_return,
                bm.volatility,
                pm.ic_mean
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            LEFT JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            ORDER BY bm.sharpe DESC
            LIMIT ?
            """,
            (stage, *excluded_family_sql(self.case_study, "t.family")[1], top_n),
        )
        if df.is_empty():
            return pl.DataFrame(schema=_BEST_SCHEMA)
        df = self._filter_active_models(df)
        if df.is_empty():
            return pl.DataFrame(schema=_BEST_SCHEMA)

        # 构建 source，并从 spec 提取 signal_method。
        df = df.with_columns(
            (
                pl.col("family") + pl.lit("/") + pl.col("config_name").fill_null(pl.lit("default"))
            ).alias("source"),
        )

        # 从 spec_json 提取 signal_method、universe_filter、exit_at_max_days。
        # `(universe_filter, exit_at_max_days)` 对用于识别 sp500_options 的
        # O'Donovan-Yu（2025）成本缓解级联执行层级：
        #   - 第 1 层（朴素 round-trip）：universe_filter="full", exit_at_max_days=10
        #   - 第 2 层（HTM，完整范围）：universe_filter="full", exit_at_max_days=None
        #   - 第 3 层（HTM，流动性 q20）：universe_filter="liquid", exit_at_max_days=None
        # 第 1、2 层的 universe_filter 都是 "full"，因此若要把全章 rank-1 固定到
        # HTM 基线，必须同时使用两个字段。其他案例默认 ("full", None)，不受影响。
        parsed = [_parse_spec(s) or {} for s in df["spec_json"].to_list()]
        methods = [strategy_view(sp).get("signal", {}).get("method", "") for sp in parsed]
        universe_filters = [
            strategy_view(sp).get("signal", {}).get("universe_filter", "full") or "full"
            for sp in parsed
        ]
        exit_at_max_days = [
            strategy_view(sp).get("signal", {}).get("exit_at_max_days") for sp in parsed
        ]
        df = df.with_columns(
            pl.Series("signal_method", methods),
            pl.Series("universe_filter", universe_filters),
            pl.Series("exit_at_max_days", exit_at_max_days, dtype=pl.Int64),
        )

        return df.select(
            "backtest_hash",
            "prediction_hash",
            "source",
            "family",
            "config_name",
            "label",
            "signal_method",
            "universe_filter",
            "exit_at_max_days",
            "sharpe",
            "cagr",
            "max_drawdown",
            "total_return",
            "volatility",
            "ic_mean",
        )

    # -----------------------------------------------------------------
    # compare_families：比较指定阶段的模型族。
    # -----------------------------------------------------------------

    def compare_families(self, stage: str = "signal") -> pl.DataFrame:
        """按回测 Sharpe 比较指定阶段的模型族。

        返回
        ----
        pl.DataFrame
            列包括：family, n, sharpe_median, sharpe_max, sharpe_q75,
            pct_positive。
        """
        df = self._query(
            f"""
            SELECT
                t.family,
                bm.sharpe
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """,
            (stage, *excluded_family_sql(self.case_study, "t.family")[1]),
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        return (
            df.group_by("family")
            .agg(
                n=pl.len(),
                sharpe_median=pl.col("sharpe").median(),
                sharpe_max=pl.col("sharpe").max(),
                sharpe_q75=pl.col("sharpe").quantile(0.75),
                pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100),
            )
            .sort("sharpe_median", descending=True)
        )

    # -----------------------------------------------------------------
    # compare_allocators：比较资产配置方法。
    # -----------------------------------------------------------------

    def compare_allocators(
        self,
        *,
        prediction_hash: str | None = None,
        stages: tuple[str, ...] = ("allocation",),
    ) -> pl.DataFrame:
        """比较 allocation 阶段的资产配置方法。

        参数
        ----
        prediction_hash : str, optional
            可选。传入后，只比较携带该 prediction_hash 的回测，支持完整或前缀匹配。
            第 20 章用它将 allocator heatmap 样本池对齐到 spine rank-1 carrier，
            使图 20.7 与表 20.6 使用同一预测。
        stages : tuple of str, default ``("allocation",)``
            待包含的回测阶段。第 20 章图 20.14 / 表 20.6 单独考察 allocator 层，
            因此只读取 ``"allocation"``。第 19 章风险覆盖属于下游层，在第 20.7 节
            另行讨论；若在这里合并，会把风险覆盖的贡献误计给 allocator。
            仅在跨阶段视图中显式传入 ``"risk_overlay"``。

        返回
        ----
        pl.DataFrame
            列包括：allocator, n, avg_sharpe, best_sharpe, avg_max_dd。
        """
        if not stages:
            return pl.DataFrame()
        placeholders = ", ".join("?" for _ in stages)
        sql = f"""
            SELECT
                b.spec_json,
                t.family,
                t.config_name,
                bm.sharpe,
                bm.max_drawdown
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.stage IN ({placeholders})
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
        """
        params: tuple = tuple(stages)
        if prediction_hash:
            sql += " AND b.prediction_hash LIKE ?"
            params = (*params, prediction_hash + "%")
        df = self._query(sql, params)
        if df.is_empty():
            return df

        # 从 spec_json 提取 allocator。无法解析的 spec 记为 "unknown"；缺少 allocation
        # 键也记为 "unknown"。这样，spec 只包含风险覆盖而未显式声明 allocator 的
        # risk_overlay 记录，不会被静默归入 equal_weight。第 20 章图 20.7 / 表 20.6
        # 以 spec 而非 engine 默认值定义 allocator 方法语义。
        def _allocator_from(s: str | None) -> str:
            spec = _parse_spec(s)
            if spec is None:
                return "unknown"
            method = strategy_view(spec).get("allocation", {}).get("method")
            return method if method else "unknown"

        allocators = [_allocator_from(s) for s in df["spec_json"].to_list()]
        df = df.with_columns(pl.Series("allocator", allocators))
        df = df.filter(pl.col("allocator") != "unknown")
        if df.is_empty():
            return df

        return (
            df.group_by("allocator")
            .agg(
                n=pl.len(),
                avg_sharpe=pl.col("sharpe").mean(),
                best_sharpe=pl.col("sharpe").max(),
                avg_max_dd=pl.col("max_drawdown").mean(),
            )
            .sort("avg_sharpe", descending=True)
        )

    # -----------------------------------------------------------------
    # inspect：查看单次回测的完整详情。
    # -----------------------------------------------------------------

    def inspect(self, backtest_hash: str) -> BacktestDetail:
        """加载单次回测运行的完整详情。

        参数
        ----
        backtest_hash : str
            回测 hash 的完整值或前缀。

        返回
        ----
        BacktestDetail
        """
        # 支持前缀匹配。
        df = self._query(
            """
            SELECT
                b.backtest_hash,
                b.prediction_hash,
                b.stage,
                b.spec_json,
                t.family,
                t.config_name
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.backtest_hash LIKE ?
            LIMIT 1
            """,
            (backtest_hash + "%",),
        )
        if df.is_empty():
            raise KeyError(f"No backtest found matching '{backtest_hash}'")

        row = df.row(0, named=True)
        b_hash = row["backtest_hash"]

        # 加载宽表格式指标，每列对应一项指标。
        metrics_df = self._query(
            "SELECT * FROM backtest_metrics WHERE backtest_hash = ?",
            (b_hash,),
        )
        metrics = {}
        if not metrics_df.is_empty():
            row_dict = metrics_df.row(0, named=True)
            metrics = {
                k: v
                for k, v in row_dict.items()
                if k not in ("backtest_hash", "computed_at") and v is not None
            }

        # 解析 spec。
        spec = {}
        if row["spec_json"]:
            import contextlib

            with contextlib.suppress(json.JSONDecodeError, TypeError):
                spec = json.loads(row["spec_json"])

        # 文件路径。
        bt_dir = self._backtest_dir(b_hash)
        returns_path = bt_dir / "daily_returns.parquet"
        trades_path = bt_dir / "trades.parquet"
        weights_path = bt_dir / "weights.parquet"

        source = None
        if row.get("family"):
            config = row.get("config_name") or "default"
            source = f"{row['family']}/{config}"

        return BacktestDetail(
            backtest_hash=b_hash,
            prediction_hash=row["prediction_hash"],
            stage=row["stage"],
            spec=spec,
            metrics=metrics,
            daily_returns_path=returns_path if returns_path.exists() else None,
            trades_path=trades_path if trades_path.exists() else None,
            weights_path=weights_path if weights_path.exists() else None,
            source=source,
        )

    # -----------------------------------------------------------------
    # progression：查看同一预测在各阶段的 Sharpe。
    # -----------------------------------------------------------------

    def progression(
        self,
        prediction_hash: str,
        *,
        universe_filter: str | None | object = _UNSET,
        exit_at_max_days: int | None | object = _UNSET,
    ) -> pl.DataFrame:
        """展示指定预测的 Sharpe 如何随 pipeline 阶段变化。

        查找该 prediction hash 在各阶段的最佳回测，并展示依次加入资产配置、成本和
        风险覆盖后，表现如何变化。

        参数
        ----
        prediction_hash : str
            待沿 pipeline 追踪的预测集。
        universe_filter : str, None, or _UNSET, optional
            可选。设为字符串时，只保留 ``strategy.signal.universe_filter`` 匹配的回测；
            spec 中空值默认视为 ``"full"``，使未显式配置 universe_filter 的案例仍可匹配。
            保持默认 ``_UNSET`` 时不筛选。用于区分 sp500_options 的完整范围与
            流动性执行状态。
        exit_at_max_days : int, None, or _UNSET, optional
            可选。显式设为 ``None`` 时，只保留 spec 未设置 ``exit_at_max_days`` 的回测，
            即 HTM 状态；设为整数时精确匹配；保持默认 ``_UNSET`` 时不筛选。
            它与 ``universe_filter`` 配合，可在全部阶段将 sp500_options 固定到
            特定级联层级，而不仅是信号阶段。

        返回
        ----
        pl.DataFrame
            列包括：stage, sharpe, cagr, max_drawdown, backtest_hash。
        """
        clauses = [
            "b.prediction_hash = ?",
            "b.stage IS NOT NULL",
            "bm.sharpe IS NOT NULL",
            "(bm.num_trades IS NULL OR bm.num_trades > 0)",
        ]
        params: list[object] = [prediction_hash]
        if universe_filter is not _UNSET:
            clauses.append(
                "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
            )
            params.append(universe_filter)
        if exit_at_max_days is not _UNSET:
            if exit_at_max_days is None:
                clauses.append(
                    "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
                )
            else:
                clauses.append(
                    "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?"
                )
                params.append(exit_at_max_days)
        where_sql = " AND ".join(clauses)
        df = self._query(
            f"""
            SELECT
                b.stage,
                b.backtest_hash,
                bm.sharpe,
                bm.cagr,
                bm.max_drawdown
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE {where_sql}
            ORDER BY bm.sharpe DESC
            """,
            tuple(params),
        )
        if df.is_empty():
            return df

        # 每个阶段保留 Sharpe 最佳结果。
        stage_order = {"signal": 0, "allocation": 1, "cost_sensitivity": 2, "risk_overlay": 3}
        best_per_stage = df.sort("sharpe", descending=True).group_by("stage").first()

        # 按 pipeline 顺序排序。
        return (
            best_per_stage.with_columns(
                pl.col("stage").replace_strict(stage_order, default=99).alias("_order")
            )
            .sort("_order")
            .drop("_order")
        )

    # -----------------------------------------------------------------
    # deflated_sharpe：根据 registry 数据计算 DSR。
    # -----------------------------------------------------------------

    def deflated_sharpe(
        self,
        stage: str = "signal",
        *,
        top_n: int = 20,
        periods_per_year: int = 252,
    ) -> pl.DataFrame:
        """返回逐变体 Sharpe，并为模型族领先者提供选择偏差 DSR。

        逐变体 PSR，即单策略 skill 概率且不做多重检验校正，根据
        ``daily_returns.parquet`` 即时计算。

        选择偏差 DSR / RAS / Reality Check / PBO 来自持久化的 ``cohort_metrics`` 表，
        条件为 cohort_type='family'、leader_hash=backtest_hash。为保持向后兼容，
        ``deflated_sharpe``、``expected_max_sharpe``、``dsr_pvalue``、
        ``significant`` 列承载 **effective-rank（ER）DSR**，这是库维护者建议的默认值。
        同时提供 ``dsr_mp`` 和 ``dsr_raw`` 供敏感性分析。若某行不是对应
        ``(stage, label, family)`` 的模型族领先者，其选择偏差列为 NULL。

        返回
        ----
        pl.DataFrame
            列包括：source, sharpe, psr_pvalue, deflated_sharpe,
            expected_max_sharpe, dsr_pvalue, significant, is_best,
            dsr_mp, dsr_mp_pvalue, dsr_raw, dsr_raw_pvalue, k_variants,
            n_trials_effective_er, n_trials_effective_mp, ras_leader,
            ras_pvalue, reality_check_pvalue, pbo, family, label。
        """
        from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

        top = self.best(stage=stage, top_n=top_n)
        if top.is_empty():
            return pl.DataFrame()

        per_variant_psr: dict[str, float | None] = {}
        for row in top.iter_rows(named=True):
            b_hash = row["backtest_hash"]
            returns_path = self._backtest_dir(b_hash) / "daily_returns.parquet"
            if not returns_path.exists():
                per_variant_psr[b_hash] = None
                continue
            ret_df = pl.read_parquet(returns_path)
            if "daily_return" not in ret_df.columns:
                per_variant_psr[b_hash] = None
                continue
            arr = ret_df["daily_return"].to_numpy()
            if np.std(arr, ddof=1) <= 1e-10:
                per_variant_psr[b_hash] = None
                continue
            try:
                psr = deflated_sharpe_ratio([arr], periods_per_year=periods_per_year)
                per_variant_psr[b_hash] = float(psr.p_value)
            except Exception:  # pragma: no cover
                per_variant_psr[b_hash] = None

        hashes = top["backtest_hash"].to_list()
        placeholders = ",".join("?" for _ in hashes)
        cm = self._query(
            f"""
            SELECT leader_hash, k_variants,
                   n_trials_effective_mp, n_trials_effective_er,
                   dsr_raw, dsr_raw_pvalue,
                   dsr_mp,  dsr_mp_pvalue,
                   dsr_er,  dsr_er_pvalue, expected_max_sharpe_er,
                   ras_leader, ras_pvalue,
                   reality_check_pvalue, pbo
            FROM cohort_metrics
            WHERE cohort_type = 'family' AND stage = ?
              AND leader_hash IN ({placeholders})
            """,
            (stage, *hashes),
        )
        cm_by_hash: dict[str, dict] = {}
        if not cm.is_empty():
            for r in cm.iter_rows(named=True):
                cm_by_hash[r["leader_hash"]] = r

        def _round(x, n=4):
            return round(x, n) if x is not None else None

        rows = []
        for r in top.iter_rows(named=True):
            b_hash = r["backtest_hash"]
            cmr = cm_by_hash.get(b_hash)
            is_leader = cmr is not None
            dsr_er_p = cmr["dsr_er_pvalue"] if is_leader else None
            rows.append(
                {
                    "source": r["source"],
                    "family": r["family"],
                    "label": r["label"],
                    "sharpe": _round(r["sharpe"]),
                    "psr_pvalue": _round(per_variant_psr.get(b_hash)),
                    "deflated_sharpe": _round(cmr["dsr_er"]) if is_leader else None,
                    "expected_max_sharpe": _round(cmr["expected_max_sharpe_er"])
                    if is_leader
                    else None,
                    "dsr_pvalue": _round(dsr_er_p),
                    "significant": (dsr_er_p is not None and dsr_er_p < 0.05)
                    if is_leader
                    else None,
                    "is_best": is_leader,
                    "dsr_mp": _round(cmr["dsr_mp"]) if is_leader else None,
                    "dsr_mp_pvalue": _round(cmr["dsr_mp_pvalue"]) if is_leader else None,
                    "dsr_raw": _round(cmr["dsr_raw"]) if is_leader else None,
                    "dsr_raw_pvalue": _round(cmr["dsr_raw_pvalue"]) if is_leader else None,
                    "k_variants": cmr["k_variants"] if is_leader else None,
                    "n_trials_effective_er": _round(cmr["n_trials_effective_er"], 1)
                    if is_leader
                    else None,
                    "n_trials_effective_mp": _round(cmr["n_trials_effective_mp"], 1)
                    if is_leader
                    else None,
                    "ras_leader": _round(cmr["ras_leader"]) if is_leader else None,
                    "ras_pvalue": _round(cmr["ras_pvalue"]) if is_leader else None,
                    "reality_check_pvalue": _round(cmr["reality_check_pvalue"])
                    if is_leader
                    else None,
                    "pbo": _round(cmr["pbo"]) if is_leader else None,
                }
            )
        return pl.DataFrame(rows).sort("sharpe", descending=True, nulls_last=True)

    # -----------------------------------------------------------------
    # cost_sensitivity：根据 registry 进行盈亏平衡分析。
    # -----------------------------------------------------------------

    def cost_sensitivity(self, *, prediction_hash: str | None = None) -> pl.DataFrame:
        """加载 cost_sensitivity 阶段的成本敏感性结果。

        只返回 bps 状态，即 ``commission.model='percentage'``。按股成本记录的
        ``commission.rate=0`` 且 ``slippage.rate=0``，因此推导出的 ``cost_bps``
        会机械性等于 0，并全部堆积在 bps 轴原点。需要同时绘制两种状态的 notebooks
        必须直接查询 registry，示例见 ``etfs/16_costs.py::load_cost_rows``。

        参数
        ----
        prediction_hash : str, optional
            可选。传入后，只保留该预测对应的成本记录。对固定 carrier 的案例，
            例如 nasdaq 的 cost-feasible ensemble，必须限定 carrier，避免完整投资范围的
            成本失败演示记录混入主要结果。

        返回
        ----
        pl.DataFrame
            列包括：cost_bps, sharpe, max_drawdown, allocator。
        """
        pred_clause = "" if prediction_hash is None else " AND b.prediction_hash = ?"
        params = () if prediction_hash is None else (prediction_hash,)
        df = self._query(
            f"""
            SELECT
                b.spec_json,
                bm.sharpe,
                bm.max_drawdown
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.stage = 'cost_sensitivity'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              AND json_extract(b.spec_json, '$.backtest_config.commission.model') = 'percentage'
              {pred_clause}
            """,
            params,
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        # 从 spec 提取 cost_bps 与 allocator。
        rows = []
        for spec_str, sharpe, max_dd in zip(
            df["spec_json"].to_list(),
            df["sharpe"].to_list(),
            df["max_drawdown"].to_list(),
            strict=False,
        ):
            spec = _parse_spec(spec_str) or {}
            costs = cost_view(spec)
            cost_bps = costs.get("commission_bps", 0) + costs.get("slippage_bps", 0)
            allocator = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
            rows.append(
                {
                    "cost_bps": cost_bps,
                    "sharpe": sharpe,
                    "max_drawdown": max_dd,
                    "allocator": allocator,
                }
            )

        return pl.DataFrame(rows).sort("cost_bps")

    # -----------------------------------------------------------------
    # risk_impact：根据 registry 比较风险覆盖效果。
    # -----------------------------------------------------------------

    def risk_impact(self, *, prediction_hash: str | None = None) -> pl.DataFrame:
        """加载风险覆盖结果，并计算其相对于基线的影响。

        参数
        ----
        prediction_hash : str, optional
            可选。传入后，只保留该预测对应的风险覆盖记录。对固定 carrier 的案例，
            例如 nasdaq 的 cost-feasible ensemble，必须限定 carrier，避免完整投资范围的
            风险覆盖演示记录混入主要结果。

        返回
        ----
        pl.DataFrame
            列包括：risk_name, risk_type, sharpe, max_drawdown,
            num_trades, baseline_sharpe, sharpe_delta。
        """
        pred_clause = "" if prediction_hash is None else " AND b.prediction_hash = ?"
        pred_params = () if prediction_hash is None else (prediction_hash,)
        df = self._query(
            f"""
            SELECT
                b.spec_json,
                t.family,
                t.config_name,
                bm.sharpe,
                bm.max_drawdown,
                bm.num_trades
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.stage = 'risk_overlay'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {pred_clause}
            """,
            tuple(excluded_family_sql(self.case_study, "t.family")[1]) + pred_params,
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        rows = []
        for spec_str, sharpe, max_dd, trades in zip(
            df["spec_json"].to_list(),
            df["sharpe"].to_list(),
            df["max_drawdown"].to_list(),
            df["num_trades"].to_list(),
            strict=False,
        ):
            spec = _parse_spec(spec_str) or {}
            risk = strategy_view(spec).get("risk", {})
            risk_name = risk.get("name", "unknown")

            # 判断风险类型。
            pos_rules = risk.get("position_rules", [])
            port_limits = risk.get("portfolio_limits", [])
            if risk_name == "baseline":
                risk_type = "baseline"
            elif pos_rules:
                risk_type = pos_rules[0].get("type", "unknown")
            elif port_limits:
                risk_type = port_limits[0].get("type", "unknown")
            else:
                risk_type = "unknown"

            rows.append(
                {
                    "risk_name": risk_name,
                    "risk_type": risk_type,
                    "sharpe": sharpe,
                    "max_drawdown": max_dd,
                    "num_trades": trades,
                }
            )

        result = pl.DataFrame(rows)

        # 计算基线：风险覆盖效果相对于未覆盖 Sharpe 衡量。未固定 carrier、使用整个
        # registry 时，基线是 allocation 阶段最佳 Sharpe，这是风险覆盖位于 allocator
        # 下游的常规 pipeline。若比较固定到某个 carrier 预测，例如没有 allocation
        # 阶段的 nasdaq 信号阶段 slot ensemble，则基线应是该 carrier 在 signal 和
        # allocation 记录中的自身未覆盖 Sharpe；否则 registry 全局 allocation 最大值
        # 会返回无关的完整投资范围策略。
        baseline_stage_clause = (
            "b.stage = 'allocation'"
            if prediction_hash is None
            else "b.stage IN ('signal', 'allocation')"
        )
        baseline_df = self._query(
            f"""
            SELECT
                bm.sharpe,
                t.family,
                t.config_name
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE {baseline_stage_clause}
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {pred_clause}
            """,
            tuple(excluded_family_sql(self.case_study, "t.family")[1]) + pred_params,
        )
        baseline_df = self._filter_active_models(baseline_df)
        baseline_sharpe = baseline_df["sharpe"].max() if not baseline_df.is_empty() else None

        if baseline_sharpe is not None:
            result = result.with_columns(
                pl.lit(baseline_sharpe).alias("baseline_sharpe"),
                (pl.col("sharpe") - baseline_sharpe).alias("sharpe_delta"),
            )
        else:
            result = result.with_columns(
                pl.lit(None).cast(pl.Float64).alias("baseline_sharpe"),
                pl.lit(None).cast(pl.Float64).alias("sharpe_delta"),
            )

        return result.sort("sharpe", descending=True)

    # -----------------------------------------------------------------
    # fold_performance：逐 fold 回测指标。
    # -----------------------------------------------------------------

    def fold_performance(self, backtest_hash: str) -> pl.DataFrame:
        """返回单次回测的逐 fold 指标，例如 Sharpe、max_dd。

        参数
        ----
        backtest_hash : str
            回测 hash 的完整值或前缀。

        返回
        ----
        pl.DataFrame
            列包括：fold_id, sharpe, cagr, max_drawdown, volatility,
            total_return, n_days, ...。
        """
        df = self._query(
            """
            SELECT *
            FROM backtest_fold_metrics
            WHERE backtest_hash LIKE ?
            ORDER BY fold_id
            """,
            (backtest_hash + "%",),
        )
        if df.is_empty():
            return df

        # 当前已经是宽表格式，删除内部字段。
        drop_cols = [c for c in ["backtest_hash", "computed_at"] if c in df.columns]
        if drop_cols:
            df = df.drop(drop_cols)
        return df.sort("fold_id")

    # -----------------------------------------------------------------
    # ic_sharpe_scatter：逐 fold 比较 IC 与回测 Sharpe。
    # -----------------------------------------------------------------

    def ic_sharpe_scatter(
        self,
        stage: str = "signal",
        *,
        top_n: int = 10,
    ) -> pl.DataFrame:
        """连接逐 fold 预测 IC 与逐 fold 回测 Sharpe。

        该结果支持对 fundamental law 进行实证检验：在 fold 层面绘制 IC 与已实现
        Sharpe 的关系，检查更好的预测是否确实带来更高组合收益。

        参数
        ----
        stage : str
            用于筛选回测的 pipeline 阶段。
        top_n : int
            纳入的最佳回测数量，按 headline Sharpe 排序。

        返回
        ----
        pl.DataFrame
            列包括：source, fold_id, ic, sharpe, cagr, max_drawdown。
        """
        # 获取该阶段的最佳回测。
        top = self.best(stage=stage, top_n=top_n)
        if top.is_empty():
            return pl.DataFrame()

        rows = []
        for row in top.iter_rows(named=True):
            b_hash = row["backtest_hash"]
            p_hash = row["prediction_hash"]
            source = row.get("source", b_hash[:8])

            # 获取宽表格式的回测 fold 指标。
            bt_wide = self._query(
                """
                SELECT *
                FROM backtest_fold_metrics
                WHERE backtest_hash = ?
                """,
                (b_hash,),
            )
            if bt_wide.is_empty():
                continue

            # 删除内部字段。
            drop_cols = [c for c in ["backtest_hash", "computed_at"] if c in bt_wide.columns]
            if drop_cols:
                bt_wide = bt_wide.drop(drop_cols)

            # 获取宽表格式的预测 fold 指标 IC。
            pred_folds = self._query(
                """
                SELECT fold_id, ic
                FROM fold_metrics
                WHERE prediction_hash = ?
                """,
                (p_hash,),
            )

            if pred_folds.is_empty():
                continue

            ic_df = pred_folds.select("fold_id", "ic")

            joined = bt_wide.join(ic_df, on="fold_id", how="left")
            joined = joined.with_columns(pl.lit(source).alias("source"))
            rows.append(joined)

        if not rows:
            return pl.DataFrame()

        result = pl.concat(rows, how="diagonal")

        # 选择核心字段；其余字段仍可用，但重要性较低。
        cols = ["source", "fold_id"]
        for c in ["ic", "sharpe", "cagr", "max_drawdown", "volatility", "n_days"]:
            if c in result.columns:
                cols.append(c)

        return result.select(cols).sort("source", "fold_id")

    # -----------------------------------------------------------------
    # backfill_fold_metrics：为现有回测补算 fold 指标。
    # -----------------------------------------------------------------

    def backfill_fold_metrics(
        self,
        stage: str = "signal",
        *,
        label: str = "",
        limit: int = 0,
    ) -> int:
        """为现有回测计算并保存 fold 指标。

        查找指定阶段中已有 daily_returns.parquet、但 backtest_fold_metrics 尚无记录的
        回测，然后计算并登记 fold 层面表现指标。

        参数
        ----
        stage : str
            待补算的 pipeline 阶段。
        label : str
            计算 fold 边界所用的标签名称。
        limit : int
            最多处理的回测数量，0 表示全部。

        返回
        ----
        int
            已补算的回测数量。
        """
        from case_studies.utils.registry import (
            compute_backtest_fold_metrics,
            register_backtest_fold_metrics,
        )

        # 查找没有 fold 指标的回测。
        df = self._query(
            """
            SELECT b.backtest_hash
            FROM backtest_runs b
            WHERE b.stage = ?
              AND b.backtest_hash NOT IN (
                  SELECT DISTINCT backtest_hash FROM backtest_fold_metrics
              )
            """,
            (stage,),
        )
        if df.is_empty():
            return 0

        hashes = df["backtest_hash"].to_list()

        count = 0
        for b_hash in hashes:
            if limit > 0 and count >= limit:
                break

            returns_path = self._backtest_dir(b_hash) / "daily_returns.parquet"
            if not returns_path.exists():
                continue

            daily_ret = pl.read_parquet(returns_path)
            fold_m = compute_backtest_fold_metrics(daily_ret, self.case_study, label=label)
            if fold_m:
                register_backtest_fold_metrics(self.case_study, b_hash, fold_m)
                count += 1

        return count

    # -----------------------------------------------------------------
    # search_context：指定阶段的分布统计。
    # -----------------------------------------------------------------

    def search_context(self, stage: str = "signal") -> dict[str, Any]:
        """统计指定阶段全部回测的分布。

        用于量化搜索风险：相对于完整参数扫描，最佳结果究竟有多特殊？

        返回
        ----
        dict
            键包括：total, median_sharpe, mean_sharpe, p90_sharpe,
            champion_sharpe, champion_source, champion_percentile,
            pct_positive。
        """
        df = self._query(
            """
            SELECT
                bm.sharpe,
                t.family || '/' || COALESCE(t.config_name, 'default') AS source
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """,
            (stage,),
        )
        if df.is_empty():
            return {}

        sharpes = df["sharpe"].to_numpy()
        best_idx = int(np.argmax(sharpes))

        return {
            "total": len(sharpes),
            "median_sharpe": float(np.median(sharpes)),
            "mean_sharpe": float(np.mean(sharpes)),
            "p90_sharpe": float(np.percentile(sharpes, 90)),
            "champion_sharpe": float(sharpes[best_idx]),
            "champion_source": df["source"][best_idx],
            "champion_percentile": float((sharpes <= sharpes[best_idx]).sum() / len(sharpes) * 100),
            "pct_positive": float((sharpes > 0).sum() / len(sharpes) * 100),
        }

    # -----------------------------------------------------------------
    # champion_lineage：贯穿全部阶段的锁定路径。
    # -----------------------------------------------------------------

    def champion_lineage(self, prediction_hash: str) -> dict[str, dict]:
        """返回 signal -> allocation -> cost -> risk 的锁定路径。

        对每个阶段，返回指定 ``prediction_hash`` 的最佳回测，并附带 allocator、top_k、
        cost_bps、risk_type 等 spec 标注。

        返回
        ----
        dict[str, dict]
            按 stage 索引。每个值包含 sharpe、cagr、max_drawdown、backtest_hash，
            以及该阶段专属字段。
        """
        df = self._query(
            """
            SELECT
                b.stage,
                b.backtest_hash,
                b.spec_json,
                bm.sharpe,
                bm.cagr,
                bm.max_drawdown,
                bm.volatility,
                bm.total_return
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.prediction_hash = ?
              AND b.stage IS NOT NULL
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            ORDER BY bm.sharpe DESC
            """,
            (prediction_hash,),
        )
        if df.is_empty():
            return {}

        result: dict[str, dict] = {}
        stage_order = ["signal", "allocation", "cost_sensitivity", "risk_overlay"]

        for stage_name in stage_order:
            stage_df = df.filter(pl.col("stage") == stage_name)
            if stage_df.is_empty():
                continue

            row = stage_df.row(0, named=True)
            entry: dict[str, Any] = {
                "sharpe": row["sharpe"],
                "cagr": row["cagr"],
                "max_drawdown": row["max_drawdown"],
                "volatility": row["volatility"],
                "total_return": row["total_return"],
                "backtest_hash": row["backtest_hash"],
            }

            # 从 spec_json 提取阶段专属标注。
            spec = {}
            if row["spec_json"]:
                import contextlib

                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    spec = json.loads(row["spec_json"])
            strategy = strategy_view(spec)

            if stage_name == "signal":
                entry["signal_method"] = strategy.get("signal", {}).get("method", "")
                entry["top_k"] = strategy.get("signal", {}).get("top_k", None)
            elif stage_name == "allocation":
                entry["allocator"] = strategy.get("allocation", {}).get("method", "")
                entry["top_k"] = strategy.get("signal", {}).get("top_k", None)
            elif stage_name == "cost_sensitivity":
                costs = cost_view(spec)
                entry["cost_bps"] = costs.get("commission_bps", 0) + costs.get("slippage_bps", 0)
                entry["allocator"] = strategy.get("allocation", {}).get("method", "")
            elif stage_name == "risk_overlay":
                risk = strategy.get("risk", {})
                entry["risk_name"] = risk.get("name", "")
                pos_rules = risk.get("position_rules", [])
                entry["risk_type"] = pos_rules[0].get("type", "") if pos_rules else ""

            result[stage_name] = entry

        return result

    # -----------------------------------------------------------------
    # concentration_curve：allocation 阶段的 Sharpe 与 top_k 关系。
    # -----------------------------------------------------------------

    def concentration_curve(self, prediction_hash: str) -> pl.DataFrame:
        """返回指定预测在 allocation 阶段的 Sharpe 与 top_k 关系。

        展示组合集中度如何影响表现，通常比单独比较 allocator 更有信息量。

        返回
        ----
        pl.DataFrame
            列包括：top_k, allocator, sharpe, max_drawdown, cagr。
        """
        df = self._query(
            """
            SELECT
                b.spec_json,
                bm.sharpe,
                bm.max_drawdown,
                bm.cagr
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.prediction_hash = ?
              AND b.stage = 'allocation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """,
            (prediction_hash,),
        )
        if df.is_empty():
            return df

        rows = []
        for spec_str, sharpe, max_dd, cagr in zip(
            df["spec_json"].to_list(),
            df["sharpe"].to_list(),
            df["max_drawdown"].to_list(),
            df["cagr"].to_list(),
            strict=False,
        ):
            spec = _parse_spec(spec_str) or {}
            strategy = strategy_view(spec)
            top_k = strategy.get("signal", {}).get("top_k", None)
            allocator = strategy.get("allocation", {}).get("method", "equal_weight")
            rows.append(
                {
                    "top_k": top_k,
                    "allocator": allocator,
                    "sharpe": sharpe,
                    "max_drawdown": max_dd,
                    "cagr": cagr,
                }
            )

        return pl.DataFrame(rows).sort("top_k")

    # -----------------------------------------------------------------
    # 对象表示。
    # -----------------------------------------------------------------

    def __repr__(self) -> str:
        counts = self.summary()
        total = sum(counts.values())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        return f"BacktestExplorer('{self.case_study}', {total} runs: {parts})"
