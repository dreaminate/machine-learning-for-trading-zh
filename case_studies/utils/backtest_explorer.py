"""面向读者的 API，用于从注册表探索回测结果。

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
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from case_studies.utils.backtest_presets import cost_view, strategy_view
from case_studies.utils.notebook_contracts import (
    excluded_family_sql,
    filter_active_model_rows,
    full_coverage_prediction_sql,
)
from case_studies.utils.sweep_config import top_n_cap
from case_studies.utils.uncertainty import STAGE_SEQUENCE, cohort_member_digest

# 用于区分“不筛选”和“匹配 exit_at_max_days IS NULL”的哨兵值。
_UNSET = object()

# BacktestExplorer.best() 输出的规范 schema。用于构造结构稳定的空 DataFrame，使下游 `.select("source", ...)`
# 显示 "(no matching rows)"，而不是含义不明的 ColumnNotFoundError。
_BEST_SCHEMA: dict[str, pl.DataType] = {
    "backtest_hash": pl.Utf8,
    "prediction_hash": pl.Utf8,
    "source": pl.Utf8,
    "family": pl.Utf8,
    "config_name": pl.Utf8,
    # 每个检查点都会发布一组预测，而不同检查点分别排名；因此若没有这两列，十行表中可能六次显示同一配置，
    # 且 Sharpe 各不相同，却没有说明差异来自何处。
    # us_firm_characteristics 的测量结果：fwd_ret_1m 的信号阶段前十条记录中，有六条是 gbm/leaves_7_mse，
    # top_k 为 50，iterations 从 200 到 450。
    "checkpoint_kind": pl.Utf8,
    "checkpoint_value": pl.Int64,
    "label": pl.Utf8,
    "signal_method": pl.Utf8,
    # 入场方案扫描只改变集中度，因此缺少此列时，排名前十的表看起来会像同一策略以不同 Sharpe 重复出现。
    "top_k": pl.Int64,
    "universe_filter": pl.Utf8,
    "exit_at_max_days": pl.Int64,
    "sharpe": pl.Float64,
    "cagr": pl.Float64,
    "max_drawdown": pl.Float64,
    "total_return": pl.Float64,
    "volatility": pl.Float64,
    "ic_mean": pl.Float64,
    "ic_mean_daily": pl.Float64,
    "ic_ci_lo": pl.Float64,
    "ic_ci_hi": pl.Float64,
    "ic_n_days": pl.Float64,
}


def _drop_rows_a_reader_cannot_tell_apart(df: pl.DataFrame) -> pl.DataFrame:
    """合并除哈希外所有列都相同的排行榜记录。

    若为配置添加其从未设置过的 spec 字段，配置仍会保留原有结果：身份发生变化，数值没有变化。
    2026-09-14 对九个注册表进行测量，按预测及读者看到的策略视图归组：
    ``us_firm_characteristics`` 中，240 个资产配置方案里有 80 个重复项，2,276 个信号配置里有 912 个重复项；
    ``etfs`` 中，1,767 个配置有 424 个重复项；``crypto_perps_funding`` 中，2,109 个配置有 273 个重复项。
    总计 1,689 对，每一对的 Sharpe 都一致。有一对存在差异：两个 spec 分别将
    ``account.lock_notional_update_mode`` 从未设置改为 ``position_legs``，将
    ``position_sizing.share_rounding`` 从未设置改为 ``nearest``；这两项此前都是隐式默认值，后来由配置
    schema 明确写出。因此，schema 变更重新生成了身份键，但没有改变任何可测量结果。

    ``best`` 会对注册表中的每一代记录排名，因此重复行会同时参与竞争，十行表格可能只显示五个配置。
    这与更低一层仅凭 ``signal_method`` 排名时的缺陷相同：当时显示列无法区分确实不同的记录；此处的记录
    则完全相同。

    修复此问题所需的规则只做到最小范围：仅当调用方收到的每一列（``backtest_hash`` 除外）都与已保留的一行
    相同时，才丢弃该行。读者无法从这种重复行中读到任何新信息，因此不会丢失信息；查询现有的
    ``sharpe DESC, backtest_hash ASC`` 排序会保留每组中的第一行。因此，任何依据 ``best`` 选择结果的逻辑
    答案都不会变化，只会移除后续重复项。
    """
    return df.unique(
        subset=[c for c in df.columns if c != "backtest_hash"],
        keep="first",
        maintain_order=True,
    )


# BacktestExplorer.specs() 输出的规范 schema。此处显式声明，而非从数据推断：
# polars 会将空列设为 Null；对 Null 序列调用 `.str.json_path_match` 会引发 SchemaError，而不是返回空结果。
# 若笔记本查询的阶段在注册表中没有记录，它会在之后几个单元格因列类型失败，
# 将本来是空扫描的问题误报为 schema 问题。
# 。
_SPEC_SCHEMA: dict[str, pl.DataType] = {
    "backtest_hash": pl.Utf8,
    "stage": pl.Utf8,
    "spec_json": pl.Utf8,
}

# ---------------------------------------------------------------------------
# 结果容器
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
# spec 字符串解析辅助函数
# ---------------------------------------------------------------------------


def _parse_spec(spec_str: str | None) -> dict | None:
    """返回解析后的 JSON spec 字典；无法解析时返回 None。

    以下情况会返回 None：
      1. ``spec_str is None``（注册表中的 NULL）
      2. ``spec_str == ""``（空字符串）
      3. ``spec_str`` 不是合法 JSON（写入被截断）
      4. 解析后的值不是字典（例如 ``"42"`` → int，``"null"``
         → None，``"[1, 2]"`` → list）——将其传入 ``strategy_view`` 或 ``cost_view`` 的调用方依赖字典结构的输入。

    若调用方不需要区分“无法解析”和“空字典”，可以写 ``_parse_spec(s) or {}`` 来确保得到字典。
    需要区分的调用方（例如 ``compare_allocators``：无法解析的记录返回 "unknown"，成功解析但缺少资产配置方法
    的 spec 返回 "equal_weight"）会显式检查 ``is None``。

    该函数替代了五处相同的解析并设置默认值的代码。
    """
    if not spec_str:
        return None
    # 注意：这里只捕获 JSONDecodeError，不捕获 TypeError。原调用位置曾出于防御目的同时捕获两者，但 json.loads
    # 只会在输入不是字符串时引发 TypeError；对于类型正确的调用方，``if not spec_str`` 检查与 str|None 类型标注
    # 已使这种情况无法发生。``(A, B)`` 元组形式也是 ruff 0.15 在 py314 目标下会改写成 Python 2 风格逗号形式的
    # 写法，之后会在 Python 3.12 CI 中失败。
    try:
        value = json.loads(spec_str)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# ---------------------------------------------------------------------------
# 浏览器接口
# ---------------------------------------------------------------------------


class BacktestExplorer:
    """用于查询回测结果的高级读取 API。

    所有数据均从 ``registry.db`` 读取，无需 JSON 文件。
    """

    def __init__(self, case_study: str, *, case_dir: Path | None = None):
        from utils.paths import get_case_study_dir

        self.case_study = case_study
        self.case_dir = case_dir or get_case_study_dir(case_study)
        self._db_path = self.case_dir / "run_log" / "registry.db"
        if not self._db_path.exists():
            raise FileNotFoundError(f"No registry.db found for '{case_study}' at {self._db_path}")

    # -- 辅助函数 --

    def _query(self, sql: str, params: tuple = ()) -> pl.DataFrame:
        db = sqlite3.connect(str(self._db_path))
        db.row_factory = sqlite3.Row
        try:
            rows = db.execute(sql, params).fetchall()
            if not rows:
                return pl.DataFrame()
            # 扫描所有记录推断 schema，而不是默认的前 100 条。注册表初次写入后新增的指标，在此前所有记录中都是 NULL，
            # 因此若查询先读到超过 100 条这类记录，再遇到第一个有效值，就会把列推断为 `Null`，随后在该列引发
            # `could not append value: 0.0 of type: f64`。`ruin` 指标在 #834 开始记录后，曾让 `etfs` 出现此情况：
            # 先有 180 个 NULL，再出现一个浮点数。代价是对已在内存中的记录额外再遍历一次。
            return pl.DataFrame([dict(r) for r in rows], infer_schema_length=None)
        finally:
            db.close()

    def _has_metric_column(self, column: str) -> bool:
        """判断此注册表的 ``backtest_metrics`` 是否包含该列。

        在某项指标出现之前写入的注册表不会包含对应的列；选择不存在的列会触发 SQLite 错误，而不会返回 NULL。
        """
        db = sqlite3.connect(str(self._db_path))
        try:
            return column in {
                row[1] for row in db.execute("PRAGMA table_info(backtest_metrics)").fetchall()
            }
        finally:
            db.close()

    def _backtest_dir(self, b_hash: str) -> Path:
        return self.case_dir / "run_log" / "backtest" / b_hash

    def _filter_active_models(self, df: pl.DataFrame) -> pl.DataFrame:
        return filter_active_model_rows(df, self.case_study)

    # -----------------------------------------------------------------
    # summary：已运行哪些内容？
    # -----------------------------------------------------------------

    def summary(self) -> dict[str, int]:
        """按阶段统计回测运行次数。

        返回值
        -------
        dict[str, int]
            例如 {"signal": 3336, "allocation": 329, ...}
        """
        df = self._query(
            "SELECT stage, COUNT(*) AS n FROM backtest_runs GROUP BY stage ORDER BY n DESC"
        )
        if df.is_empty():
            return {}
        return dict(zip(df["stage"].to_list(), df["n"].to_list(), strict=False))

    def specs(self, stages: str | Iterable[str]) -> pl.DataFrame:
        """返回 ``stages`` 中每次回测的哈希及其 spec JSON；即使结果为空，结构也保持稳定。

        ``best()`` 返回回测指标及生成该结果的模型，而不是扫描所改变的策略维度，例如入场方案的 ``top_k`` 和
        配置器。这些信息存储在 spec 中，因此需要改变这些维度的笔记本会在此处读取，并通过
        ``backtest_hash`` 进行联接，而不是自行打开 ``registry.db``。

        无论是否匹配到记录，都会返回 ``_SPEC_SCHEMA`` 中声明的列，因此调用方的 ``json_path_match`` 会处理
        String 类型并返回空数据框，而不会因 Null 列而报错。
        """
        wanted = [stages] if isinstance(stages, str) else list(stages)
        if not wanted:
            return pl.DataFrame(schema=_SPEC_SCHEMA)
        placeholders = ", ".join("?" * len(wanted))
        df = self._query(
            "SELECT backtest_hash, stage, spec_json FROM backtest_runs "
            f"WHERE stage IN ({placeholders})",
            tuple(wanted),
        )
        if df.is_empty():
            return pl.DataFrame(schema=_SPEC_SCHEMA)
        return df.select(
            [pl.col(name).cast(dtype).alias(name) for name, dtype in _SPEC_SCHEMA.items()]
        )

    # -----------------------------------------------------------------
    # best：某阶段排名靠前的回测
    # -----------------------------------------------------------------

    def _refuse_if_the_coverage_bar_emptied_it(
        self,
        stage: str,
        label: str | None,
        prediction_hashes: tuple[str, ...] | list[str] | None,
    ) -> None:
        """当前阶段存在回测，但没有完整运行时抛出异常。

        `full_coverage_prediction_sql` 只保留 `ic_n_days` 等于其 `(split, family, label)` 组合最大值的记录；
        该最大值取自整个样本总体，而非已有回测的子集。这是有意为之：该门槛用于识别*完整*运行，
        `reference/CASE_STUDY_PIPELINE.md` 第 10 节对此定义为“只有当 `n_null == 0` 且 `ic_n_days == max` 时，
        结果才计入”。之所以设定这一门槛，是因为不完整运行会制造虚假的领先者。若只在恰好已有回测的记录中
        求最大值，不完整运行就能自行设定门槛；只要没有完整运行被回测，它便可能胜出。这正是该筛选条款要
        避免的故障。

        因此，此处返回空结果是在陈述一个真实情况：该样本总体中没有完整运行在此阶段有回测记录。但这并不等同于
        “没有任何回测”，而空数据框表达的是后者。预览缩减后，这两种情况会分开：etfs 中有 6 个预测的限定总体
        和 1 条回测记录，其最大覆盖率属于一个没有回测的预测。若笔记本把空数据框解读为“没有运行”，就会报告一项
        实际上无法进行的比较。这里应拒绝继续，并指出缺口。
        """
        # 这里应用实际查询中的所有筛选条件，唯独不加覆盖率子句（EXCEPT）；因此，若此处有结果而实际查询为空，
        # 就能确定是覆盖率子句排除了这些记录。若同时省略家族排除或零交易筛选，其他原因导致的排除也会被误报为
        # 覆盖率失败，从而让读者追查错误方向。`_filter_active_models` 在 `best` 的此处之后才运行，不可能导致
        # 查询结果为空。
        rows = self._query(
            f"""
            SELECT t.family, t.label, pm.ic_n_days, p.prediction_hash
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
              {" AND t.label = ?" if label else ""}
              {
                " AND p.prediction_hash IN (" + ", ".join("?" for _ in prediction_hashes) + ")"
                if prediction_hashes
                else ""
            }
            """,
            (
                stage,
                *excluded_family_sql(self.case_study, "t.family")[1],
                *([label] if label else []),
                *(prediction_hashes or ()),
            ),
        )
        if rows.is_empty():
            return
        detail = ", ".join(
            f"{family}/{row_label} {hash_} covers {days if days is not None else 'no'} days"
            for family, row_label, days, hash_ in rows.rows()
        )
        raise RuntimeError(
            f"every backtest at stage {stage!r} sits below its family's coverage bar, so the "
            f"complete-run filter admits none of them: {detail}. The bar is the population's "
            f"maximum ic_n_days, which is what makes a run complete - an incomplete run "
            f"compared as complete manufactures a false leader. Backtest a maximum-coverage "
            f"prediction, or say in the notebook that this population supports no comparison."
        )

    def best(
        self,
        stage: str = "signal",
        *,
        top_n: int = 10,
        metric: str = "sharpe",
        label: str | None = None,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> pl.DataFrame:
        """返回指定阶段按 ``metric`` 排序的 Top-N 回测。

        ``top_n=0`` 表示返回所有匹配的回测；其他情况下返回数量由 ``sweep_config.top_n_cap`` 给出。
        过去若要统计整个 cohort，需要通过 ``_UNBOUNDED_COHORT`` 哨兵值请求超过任何 cohort 容量的行数，
        其值为一百万，因为 0 会将结果截断为空。

        返回值
        -------
        pl.DataFrame
            列：backtest_hash, prediction_hash, source, family,
            config_name, checkpoint_kind, checkpoint_value, label,
            signal_method, top_k, universe_filter, exit_at_max_days, sharpe,
            cagr, max_drawdown, total_return, volatility, ic_mean,
            ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_n_days
        """
        cap = top_n_cap(top_n)
        filter_sql = ""
        filter_params: list[str] = []
        coverage_params: list[str] = []
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if label:
            filter_sql += " AND t.label = ?"
            filter_params.append(label)
        if prediction_hashes:
            placeholders = ", ".join("?" for _ in prediction_hashes)
            filter_sql += f" AND p.prediction_hash IN ({placeholders})"
            filter_params.extend(prediction_hashes)
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            coverage_params.append(json.dumps(list(prediction_hashes)))

        df = self._query(
            f"""
            SELECT
                b.backtest_hash,
                b.prediction_hash,
                b.spec_json,
                b.stage,
                t.family,
                t.config_name,
                p.checkpoint_kind,
                p.checkpoint_value,
                t.label,
                bm.sharpe,
                bm.cagr,
                bm.max_drawdown,
                bm.total_return,
                bm.volatility,
                pm.ic_mean,
                pm.ic_mean_daily,
                pm.ic_ci_lo,
                pm.ic_ci_hi,
                pm.ic_n_days
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            LEFT JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {coverage_sql}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {filter_sql}
            ORDER BY bm.sharpe DESC, b.backtest_hash ASC
            """,
            (
                stage,
                *excluded_family_sql(self.case_study, "t.family")[1],
                *coverage_params,
                *filter_params,
            ),
        )
        if df.is_empty():
            self._refuse_if_the_coverage_bar_emptied_it(stage, label, prediction_hashes)
            return pl.DataFrame(schema=_BEST_SCHEMA)
        df = self._filter_active_models(df)
        if df.is_empty():
            return pl.DataFrame(schema=_BEST_SCHEMA)

        # 构造 source，并从 spec 中提取 signal_method。
        df = df.with_columns(
            (
                pl.col("family") + pl.lit("/") + pl.col("config_name").fill_null(pl.lit("default"))
            ).alias("source"),
        )

        # 从 spec_json 中提取 signal_method、universe_filter 和 exit_at_max_days。
        # 对 sp500_options，(universe_filter, exit_at_max_days) 组合标识 O'Donovan-Yu (2025) 成本缓解级联中的
        # 执行模式：
        #   - Rung-1（朴素往返）：universe_filter="full",  exit_at_max_days=10
        #   - Rung-2（HTM，完整池）：universe_filter="full",  exit_at_max_days=None
        #   - Rung-3（HTM，流动性 q20）：universe_filter="liquid", exit_at_max_days=None
        # Rung-1 和 Rung-2 的 universe_filter 都是 "full"；因此，要将全章 rank-1 固定到 HTM 基线，
        # 这两个字段都必不可少。其他案例研究默认使用 ("full", None)，不受影响。
        parsed = [_parse_spec(s) or {} for s in df["spec_json"].to_list()]
        methods = [strategy_view(sp).get("signal", {}).get("method", "") for sp in parsed]
        universe_filters = [
            strategy_view(sp).get("signal", {}).get("universe_filter", "full") or "full"
            for sp in parsed
        ]
        exit_at_max_days = [
            strategy_view(sp).get("signal", {}).get("exit_at_max_days") for sp in parsed
        ]
        # 基线扫描中的每个入场方案都是 `equal_weight_top_k`，且只改变 `top_k`；因此，仅有 `signal_method` 时，
        # 前十行中的九行看起来会是同一策略。`top_k` 与 `method` 在本区块解析的 spec 中处于同一级。
        top_k = [strategy_view(sp).get("signal", {}).get("top_k") for sp in parsed]
        df = df.with_columns(
            pl.Series("signal_method", methods),
            pl.Series("top_k", top_k, dtype=pl.Int64),
            pl.Series("universe_filter", universe_filters),
            pl.Series("exit_at_max_days", exit_at_max_days, dtype=pl.Int64),
        )

        ranked = _drop_rows_a_reader_cannot_tell_apart(
            df.select(
                "backtest_hash",
                "prediction_hash",
                "source",
                "family",
                "config_name",
                "checkpoint_kind",
                "checkpoint_value",
                "label",
                "signal_method",
                "top_k",
                "universe_filter",
                "exit_at_max_days",
                "sharpe",
                "cagr",
                "max_drawdown",
                "total_return",
                "volatility",
                "ic_mean",
                "ic_mean_daily",
                "ic_ci_lo",
                "ic_ci_hi",
                "ic_n_days",
            )
        )
        return ranked if cap is None else ranked.head(cap)

    # -----------------------------------------------------------------
    # compare_families：某阶段的模型家族比较
    # -----------------------------------------------------------------

    def compare_families(
        self,
        stage: str = "signal",
        *,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
        exclude_insolvent: bool = False,
    ) -> pl.DataFrame:
        """比较指定阶段各模型家族的回测 Sharpe。

        参数
        ----------
        prediction_hashes : sequence of str, optional
            将比较范围限制为这些预测身份。此时覆盖率门槛也在这些身份内部计算，与 ``best`` 和
            ``compare_allocators`` 的口径一致：若某家族的全覆盖记录不在该样本总体内，就应按其自身范围比较，
            而不是因达不到该总体中的门槛而将其排除。空序列表示总体中没有成员，因此不会进行比较。
        exclude_insolvent : bool, default False
            仅用保持偿付能力的运行计算 Sharpe 统计，并在新增的 ``insolvent`` 列中报告未能保持偿付能力的数量。
            若某次运行的 ``max_drawdown`` 达到 -100%，其权益已降至零或更低；此后没有资本产生收益，
            后续各期只能在零或负余额上进行计算，因此 Sharpe 数值失去意义。将这些运行纳入统计会扭曲中位数，
            也可能使其占据最大值。

            这里报告数量，而不只是静默丢弃这些运行；否则家族排名只反映幸存运行：某家族十次运行中有九次权益
            降至零，也会显示剩余那一次的 Sharpe，却不说明其余九次的结果。``n`` 统计用于计算指标的偿付能力
            正常运行，``insolvent`` 统计其余运行，因此读者能看出中位数以什么条件为前提。若某家族没有任何
            偿付能力正常的运行，其统计值为 null，并排在最后。

            没有记录回撤的运行计入 ``unknown``，且不参与统计。无法证明它保持了偿付能力，但也不能说它失败了：
            将其计入 ``insolvent`` 会报告一次未经测量的破产。``n``、``insolvent`` 与 ``unknown`` 合计涵盖
            该家族的所有运行。启用此选项时，查询不会因为某次运行没有 Sharpe 就将其丢弃，因为破产运行也可能
            带有 null Sharpe；丢弃它会让全军覆没的家族完全从表中消失。Sharpe 统计会跳过没有已记录 Sharpe 的
            偿付能力正常运行，因此实际统计的运行数可能少于 ``n``：这些列统计运行次数，而不是指标观测数。

            默认关闭，因此已经按完整样本总体报告的调用方会继续报告该总体，输出列也与此前相同。

        返回值
        -------
        pl.DataFrame
            列：family, n, sharpe_median, sharpe_max, sharpe_q75,
            pct_positive - 以及 ``insolvent``、``unknown``（启用
            ``exclude_insolvent`` 时）。
        """
        scope_sql = ""
        scope_params: tuple[str, ...] = ()
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if prediction_hashes is not None:
            placeholders = ", ".join("?" for _ in prediction_hashes)
            scope_sql = f" AND p.prediction_hash IN ({placeholders})"
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            scope_params = (json.dumps(list(prediction_hashes)), *prediction_hashes)
        # 破产运行可能带有 null Sharpe；若在 SQL 中丢弃它们，就会先于 `insolvent` 计数将其移除。因此，若某个
        # 家族的每次运行都破产，它会完全退出比较，这正是此选项要揭示的幸存者偏差。启用标志后会保留这些记录，
        # Sharpe 汇总本身会跳过 null 值。
        sharpe_sql = "" if exclude_insolvent else "AND bm.sharpe IS NOT NULL"
        df = self._query(
            f"""
            SELECT
                t.family,
                bm.sharpe,
                bm.max_drawdown
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {coverage_sql}
              {sharpe_sql}
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {scope_sql}
            """,
            (stage, *excluded_family_sql(self.case_study, "t.family")[1], *scope_params),
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        if not exclude_insolvent:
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

        # 分别统计三种结果，因为没有记录回撤不等于破产：将其计入 `insolvent` 会把未经测量的失败记到该记录上。
        # 该运行的各项比较值均为 null，因此求和时会跳过它，最终只计入 `unknown`。n + insolvent + unknown
        # 涵盖该家族的每次运行。
        solvent = pl.col("max_drawdown") > -1.0
        # 筛选需要不含 null 的掩码；上面的计数不需要掩码，直接采用跳过 null 的行为。
        solvent_mask = solvent.fill_null(False)
        return (
            df.group_by("family")
            .agg(
                n=solvent.sum(),
                insolvent=(pl.col("max_drawdown") <= -1.0).sum(),
                unknown=pl.col("max_drawdown").is_null().sum(),
                sharpe_median=pl.col("sharpe").filter(solvent_mask).median(),
                sharpe_max=pl.col("sharpe").filter(solvent_mask).max(),
                sharpe_q75=pl.col("sharpe").filter(solvent_mask).quantile(0.75),
                # 使用 `mean`，而不是 `sum() / len()`：若某家族的所有运行都已破产，除数会为零；空集合的均值为 null，
                # 这表示“没有可用于计算比例的偿付能力正常运行”。
                pct_positive=(pl.col("sharpe").filter(solvent_mask) > 0).mean() * 100,
            )
            .sort("sharpe_median", descending=True, nulls_last=True)
        )

    # -----------------------------------------------------------------
    # compare_allocators：配置方法比较
    # -----------------------------------------------------------------

    def compare_allocators(
        self,
        *,
        prediction_hash: str | None = None,
        stages: tuple[str, ...] = ("allocation",),
        label: str | None = None,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> pl.DataFrame:
        """比较资产配置阶段的配置方法。

        参数
        ----------
        prediction_hash : str, optional
            若提供，则仅比较携带此 prediction_hash 的回测（完整匹配或前缀匹配）。Ch20 使用此参数，将
            配置器热力图样本对齐到主链 rank-1 承载预测，使 Figure 20.7 和 Table 20.6 读取同一个预测。
        stages : tuple of str, default ``("allocation",)``
            要纳入哪些回测阶段。Ch20 Figure 20.14 / Table 20.6 只读取 ``"allocation"``，以单独考察配置器层；
            risk overlay（ch19）是下游层，在 §20.7 中讨论，因此若在此纳入，会把覆盖层的效果计到配置器名下。
            只有在跨阶段视图中才显式传入 ``"risk_overlay"``。
        label : str, optional
            将比较范围限制为一个目标标签。发布用笔记本应传入当前使用的标签，避免累积的其他同级标签记录改变
            所报告的配置器排名。
        prediction_hashes : sequence of str, optional
            将比较范围限制为当前筛选流程推进的预测集合，排除早期扫描累积的记录。

        返回值
        -------
        pl.DataFrame
            列：allocator, n, ruined, avg_sharpe, best_sharpe, avg_max_dd。
            ``n`` 统计具有可排名 Sharpe 的运行，所有统计值都基于这些运行；``ruined`` 统计引擎因权益降至零而
            停止的运行，这些运行没有可用于排名的 Sharpe。
        """
        if not stages:
            return pl.DataFrame()
        placeholders = ", ".join("?" for _ in stages)
        # 引擎因破产而停止的运行按设计会带有 null Sharpe。
        # 若像此查询过去那样在 SQL 中丢弃它们，所有运行均破产的配置器就会完全从表中消失，
        # 只剩下的运行会被误报为整个总体。现在保留这些记录并计入 `ruined`；Sharpe 与回撤统计只基于偿付能力
        # 正常的运行，因此 `avg_max_dd` 是实际测得回撤的均值。
        ruin_select = "bm.ruin" if self._has_metric_column("ruin") else "NULL AS ruin"
        coverage_params: tuple[str, ...] = ()
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if prediction_hashes:
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            coverage_params = (json.dumps(list(prediction_hashes)),)
        sql = f"""
            SELECT
                b.spec_json,
                t.family,
                t.config_name,
                bm.sharpe,
                bm.max_drawdown,
                {ruin_select}
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.stage IN ({placeholders})
              AND p.split != 'holdout'
              {excluded_family_sql(self.case_study, "t.family")[0]}
              {coverage_sql}
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
        """
        params: tuple = (
            *stages,
            *excluded_family_sql(self.case_study, "t.family")[1],
            *coverage_params,
        )
        if prediction_hash:
            sql += " AND b.prediction_hash LIKE ?"
            params = (*params, prediction_hash + "%")
        if label:
            sql += " AND t.label = ?"
            params = (*params, label)
        if prediction_hashes:
            hash_placeholders = ", ".join("?" for _ in prediction_hashes)
            sql += f" AND p.prediction_hash IN ({hash_placeholders})"
            params = (*params, *prediction_hashes)
        df = self._query(sql, params)
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        # 从 spec_json 提取配置器。无法解析的 spec → "unknown"；
        # 缺少 allocation 键时也记为 "unknown"，避免将仅包含风险覆盖层、没有显式配置器的 risk_overlay 记录
        # 静默归入 equal_weight（Ch20 Figure 20.7 / Table 20.6 将配置方法语义固定在 spec 上，而不是引擎默认值）。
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

        # 回撤超过 -100% 表示权益已跌破零，因此该运行已破产，无论生成它的引擎是否记录了 `ruin`；
        # 在该列出现前写入的注册表只在回撤中保留了这一证据。
        ruined = (pl.col("ruin") == 1.0) | (pl.col("max_drawdown") <= -1.0)
        rankable = pl.col("sharpe").is_not_null() & ~ruined.fill_null(False)
        return (
            df.group_by("allocator")
            .agg(
                n=rankable.sum(),
                ruined=ruined.fill_null(False).sum(),
                avg_sharpe=pl.col("sharpe").filter(rankable).mean(),
                best_sharpe=pl.col("sharpe").filter(rankable).max(),
                avg_max_dd=pl.col("max_drawdown").filter(rankable).mean(),
            )
            .sort("avg_sharpe", descending=True, nulls_last=True)
        )

    # -----------------------------------------------------------------
    # inspect：单次回测的完整详情
    # -----------------------------------------------------------------

    def inspect(self, backtest_hash: str) -> BacktestDetail:
        """读取单次回测运行的完整详情。

        参数
        ----------
        backtest_hash : str
            完整的回测哈希或其前缀。

        返回值
        -------
        BacktestDetail
        """
        # 支持前缀匹配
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

        # 加载指标（宽表形式，每列对应一项指标）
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

        # 解析 spec
        spec = {}
        if row["spec_json"]:
            import contextlib

            with contextlib.suppress(json.JSONDecodeError, TypeError):
                spec = json.loads(row["spec_json"])

        # 文件路径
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
    # progression：预测在各阶段的 Sharpe 变化
    # -----------------------------------------------------------------

    def progression(
        self,
        prediction_hash: str,
        *,
        universe_filter: str | None | object = _UNSET,
        exit_at_max_days: int | None | object = _UNSET,
    ) -> pl.DataFrame:
        """展示给定预测在各阶段的 Sharpe 变化。

        找出此 prediction_hash 在每个阶段的最佳回测，并展示随着加入资产配置、成本和风险覆盖层，表现如何变化。

        参数
        ----------
        prediction_hash : str
            要沿流程追踪的预测集合。
        universe_filter : str, None, or _UNSET, optional
            若设置为字符串，则仅保留 ``strategy.signal.universe_filter`` 与之匹配的回测（将 spec 中的 null
            项视为 ``"full"``，使没有显式设置 universe_filter 的案例研究仍能匹配）。若保留为
            ``_UNSET``（默认值），则不应用过滤。用于将 sp500_options 限定在完整或流动性执行状态。
        exit_at_max_days : int, None, or _UNSET, optional
            若显式设为 ``None``，则仅保留 spec 中未设置 ``exit_at_max_days`` 的回测（HTM 状态）。若设为
            整数，则进行精确匹配。若保留为 ``_UNSET``（默认值），则不应用过滤。与 ``universe_filter``
            一起使用时，此参数会将 sp500_options 在所有阶段都固定到某个级联级别，而不只是信号阶段。

        返回值
        -------
        pl.DataFrame
            列：stage, sharpe, cagr, max_drawdown, backtest_hash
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
            ORDER BY bm.sharpe DESC, b.backtest_hash ASC
            """,
            tuple(params),
        )
        if df.is_empty():
            return df

        # 每个阶段保留 Sharpe 最高的回测
        stage_order = {s: i for i, s in enumerate(STAGE_SEQUENCE)}
        best_per_stage = df.sort("sharpe", descending=True).group_by("stage").first()

        # 按流水线阶段顺序排序
        return (
            best_per_stage.with_columns(
                pl.col("stage").replace_strict(stage_order, default=99).alias("_order")
            )
            .sort("_order")
            .drop("_order")
        )

    # -----------------------------------------------------------------
    # deflated_sharpe：根据注册表数据计算 DSR
    # -----------------------------------------------------------------

    def deflated_sharpe(
        self,
        stage: str = "signal",
        *,
        top_n: int = 20,
        periods_per_year: int = 252,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> pl.DataFrame:
        """返回每个变体的 Sharpe，并为家族领先者提供选择偏差 DSR。

        根据 ``daily_returns.parquet`` 即时计算每个变体的 PSR（单策略具备技巧的概率，不进行多重检验校正）。

        选择偏差 DSR / RAS / Reality Check / PBO 来自持久化的 ``cohort_metrics`` 表
        （cohort_type='family'，leader_hash=backtest_hash）。

        去膨胀 Sharpe 只有结合实际进行的筛选试验数才有意义。因此，当 ``prediction_hashes`` 限定排名范围时，
        仅当持久化 cohort *就是*该限定 cohort，才报告这些列。``k_variants`` 是存储的校正所依据的数量，
        ``k_variants_scoped`` 是当前限定范围内的数量；二者不一致时，选择偏差列为 null，但保留两个数量，
        让读者看出缺失的校正对应哪个样本总体，而不是误以为领先者无需校正。两个数量按相同的资格规则计算，
        因为限定 cohort 本身也是用 ``best`` 测量的。为兼容旧调用方，
        ``deflated_sharpe``、``expected_max_sharpe``、``dsr_pvalue``、``significant`` 列仍提供
        **有效秩（ER）DSR**，这是库维护者建议的默认值。另提供 ``dsr_mp`` 和 ``dsr_raw`` 供敏感性分析。
        对于不属于 ``(stage, label, family)`` 家族领先者的记录，选择偏差列为 NULL。

        返回值
        -------
        pl.DataFrame
            列：source, sharpe, psr_pvalue, deflated_sharpe,
            expected_max_sharpe, dsr_pvalue, significant, is_best,
            dsr_mp, dsr_mp_pvalue, dsr_raw, dsr_raw_pvalue, k_variants,
            k_variants_scoped, n_trials_effective_er, n_trials_effective_mp, ras_leader,
            ras_pvalue, reality_check_pvalue, pbo, family, label.
        """
        from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

        top = self.best(stage=stage, top_n=top_n, prediction_hashes=prediction_hashes)
        if top.is_empty():
            return pl.DataFrame()

        # 通过 `best` 测量限定 cohort 中每个 (family, label) 的规模，使覆盖率、排除家族和零交易回测规则
        # 都恰好应用一次。`top_n` 限制展示的行数，而不是选取所依据的 cohort，因此这里会再次进行无上限读取，
        # 而不是对 `top` 做 group-by。
        scoped_k: dict[tuple[str, str], int] = {}
        scoped_digest: dict[tuple[str, str], str] = {}
        if prediction_hashes:
            cohort = self.best(stage=stage, top_n=0, prediction_hashes=prediction_hashes)
            if not cohort.is_empty():
                grouped = cohort.group_by("family", "label").agg(
                    n=pl.len(), members=pl.col("backtest_hash")
                )
                for row in grouped.iter_rows(named=True):
                    key = (row["family"], row["label"])
                    scoped_k[key] = row["n"]
                    scoped_digest[key] = cohort_member_digest(row["members"])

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
            SELECT leader_hash, k_variants, member_digest,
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
            key = (r["family"], r["label"])
            k_scoped = scoped_k.get(key) if prediction_hashes else None
            # 只有在持久化 cohort 就是实际排名的 cohort 时才应用校正；以成员集合而非成员数量来判定：用一个已退役成员
            # 替换为一个有效成员不会改变 `k_variants`，此时若仍报告校正，就会将其用于计算时未覆盖的 cohort。
            # `member_digest` 在尚未持久化该值的旧记录中为 null；这些记录仍按数量回退，至少能捕捉严格缩小变体范围的
            # 情形；一旦其生产流程重新运行，就不再使用该回退。
            applies = is_leader and (
                not prediction_hashes
                or (
                    cmr["member_digest"] == scoped_digest.get(key)
                    if cmr["member_digest"]
                    else cmr["k_variants"] == k_scoped
                )
            )
            dsr_er_p = cmr["dsr_er_pvalue"] if applies else None
            rows.append(
                {
                    "source": r["source"],
                    "family": r["family"],
                    "label": r["label"],
                    "sharpe": _round(r["sharpe"]),
                    "psr_pvalue": _round(per_variant_psr.get(b_hash)),
                    "deflated_sharpe": _round(cmr["dsr_er"]) if applies else None,
                    "expected_max_sharpe": _round(cmr["expected_max_sharpe_er"])
                    if applies
                    else None,
                    "dsr_pvalue": _round(dsr_er_p),
                    "significant": (dsr_er_p is not None and dsr_er_p < 0.05) if applies else None,
                    "is_best": is_leader,
                    "dsr_mp": _round(cmr["dsr_mp"]) if applies else None,
                    "dsr_mp_pvalue": _round(cmr["dsr_mp_pvalue"]) if applies else None,
                    "dsr_raw": _round(cmr["dsr_raw"]) if applies else None,
                    "dsr_raw_pvalue": _round(cmr["dsr_raw_pvalue"]) if applies else None,
                    "k_variants": cmr["k_variants"] if is_leader else None,
                    "k_variants_scoped": k_scoped,
                    "n_trials_effective_er": _round(cmr["n_trials_effective_er"], 1)
                    if applies
                    else None,
                    "n_trials_effective_mp": _round(cmr["n_trials_effective_mp"], 1)
                    if applies
                    else None,
                    "ras_leader": _round(cmr["ras_leader"]) if applies else None,
                    "ras_pvalue": _round(cmr["ras_pvalue"]) if applies else None,
                    "reality_check_pvalue": _round(cmr["reality_check_pvalue"])
                    if applies
                    else None,
                    "pbo": _round(cmr["pbo"]) if applies else None,
                }
            )
        return pl.DataFrame(rows).sort("sharpe", descending=True, nulls_last=True)

    # -----------------------------------------------------------------
    # cost_sensitivity：根据注册表进行盈亏平衡分析
    # -----------------------------------------------------------------

    def cost_sensitivity(
        self,
        *,
        prediction_hash: str | None = None,
        backtest_hashes: Iterable[str] | None = None,
    ) -> pl.DataFrame:
        """加载 cost_sensitivity 阶段的成本敏感性结果。

        这里只返回 bps（``commission.model='percentage'``）成本模式；按股成本记录的 ``commission.rate=0``
        且 ``slippage.rate=0``，因此其推导出的 ``cost_bps`` 必然为 0，否则会堆积在 bps 轴原点。需要同时展示
        两种模式的笔记本必须直接查询注册表（模式见 ``etfs/16_costs.py::load_cost_rows``）。

        参数
        ----------
        prediction_hash : str, optional
            若提供，则仅保留该预测对应的成本记录。带有固定承载预测的案例研究（例如 nasdaq 的成本可行集成）
            必须限定到该承载预测，避免完整资产池中的成本失效演示记录混入摘要结果。
        backtest_hashes : iterable of str, optional
            若提供，则仅保留这些成本记录。预测并不等于策略：多个配置可以共用一个预测集合，已被取代的代次也会
            与取代它的记录使用同一个 prediction hash 留在注册表中；us_firm_characteristics 中已停用的
            ``walk_forward_v2`` conformal 扫描及其 ``walk_forward_v3`` 替代版本就是如此。按预测范围筛选会把
            两个代次画成同一条曲线。若曲线必须代表一个策略，请传入该扫描注册的哈希。

        返回值
        -------
        pl.DataFrame
            列：cost_bps, sharpe, max_drawdown, allocator
        """
        pred_clause = "" if prediction_hash is None else " AND b.prediction_hash = ?"
        params: tuple = () if prediction_hash is None else (prediction_hash,)
        hash_clause = ""
        if backtest_hashes is not None:
            selected = tuple(dict.fromkeys(backtest_hashes))
            if not selected:
                # 空选择应返回空曲线，而不是不限定范围。若不添加筛选条件，最终会返回注册表中的所有成本记录。
                return pl.DataFrame()
            hash_clause = f" AND b.backtest_hash IN ({', '.join('?' for _ in selected)})"
            params = params + selected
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
              {pred_clause}{hash_clause}
            """,
            params,
        )
        if df.is_empty():
            return df
        df = self._filter_active_models(df)
        if df.is_empty():
            return df

        # 从 spec 中提取 cost_bps 和配置器。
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
    # risk_impact：根据注册表比较风险覆盖层
    # -----------------------------------------------------------------

    def risk_impact(
        self,
        *,
        prediction_hash: str | None = None,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
        parents: Iterable[tuple[str, str, object]] | None = None,
    ) -> pl.DataFrame:
        """加载风险覆盖层结果，并计算相对于各自修改基线的影响。

        参数
        ----------
        prediction_hash : str, optional
            若提供，则仅保留该预测对应的风险覆盖记录。带有固定承载预测的案例研究（例如 nasdaq 的成本可行集成）
            必须限定到该承载预测，避免完整资产池中的覆盖层演示记录混入摘要结果。
        prediction_hashes : sequence of str, optional
            将范围限制为这些预测对应的覆盖层。覆盖层是对某个资产配置的修改；若混入调用方未扫描的预测，
            就会用从未构建过的策略来衡量这些规则。
        parents : sequence of (prediction_hash, allocator, top_k), optional
            将范围限制为基于这些资产配置规格的覆盖层。一个预测只有一个资产配置*阶段*，却可以有多个资产配置
            *父项*，由配置器和 ``top_k`` 区分；只按预测筛选，会纳入调用方未推进的组合所对应的覆盖层，
            这些覆盖层可能进入报告的领先者排名。``top_k`` 按 spec 中记录的值比较，因此 ``None`` 只匹配未
            携带 ``top_k`` 的 spec，而不会匹配所有记录。

        返回值
        -------
        pl.DataFrame
            列：risk_name, risk_type, sharpe, max_drawdown, num_trades,
            risk_triggers, allocator, prediction_hash, baseline_sharpe,
            sharpe_delta

        每个覆盖层的 ``baseline_sharpe`` 都是其所应用资产配置在不加覆盖层时的 Sharpe，按 ``(prediction_hash,
        allocator)`` 匹配。若使用整个注册表的最大值，大多数覆盖层都会与自己未修改过的策略比较；这样一来，
        仅仅因为另一个预测的资产配置表现更好，某个覆盖层就可能看起来降低了 Sharpe。
        """
        pred_clause = ""
        pred_params: tuple = ()
        if prediction_hash is not None:
            pred_clause = " AND b.prediction_hash = ?"
            pred_params = (prediction_hash,)
        elif prediction_hashes:
            pred_clause = " AND b.prediction_hash IN (SELECT value FROM json_each(?))"
            pred_params = (json.dumps(list(prediction_hashes)),)
        # 在引擎开始统计触发次数之前写入的注册表中，该列不存在；当时无法回答此列所对应的问题。
        triggers_select = (
            "bm.risk_triggers"
            if self._has_metric_column("risk_triggers")
            else "NULL AS risk_triggers"
        )
        df = self._query(
            f"""
            SELECT
                b.spec_json,
                b.prediction_hash,
                t.family,
                t.config_name,
                bm.sharpe,
                bm.max_drawdown,
                bm.num_trades,
                {triggers_select}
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
        for spec_str, pred_h, sharpe, max_dd, trades, triggers in zip(
            df["spec_json"].to_list(),
            df["prediction_hash"].to_list(),
            df["sharpe"].to_list(),
            df["max_drawdown"].to_list(),
            df["num_trades"].to_list(),
            df["risk_triggers"].to_list(),
            strict=False,
        ):
            spec = _parse_spec(spec_str) or {}
            risk = strategy_view(spec).get("risk", {})
            risk_name = risk.get("name", "unknown")

            # 确定风险类型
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
                    # 控制项触发的次数。0 表示已安装但从未触发的覆盖层；NULL 表示引擎未统计该次运行，
                    # 也就是在触发日志出现之前注册的所有记录。Sharpe 和交易次数相同，
                    # 本身都无法证明上述任一情况。
                    "risk_triggers": triggers,
                    "prediction_hash": pred_h,
                    "allocator": strategy_view(spec)
                    .get("allocation", {})
                    .get("method", "equal_weight"),
                    "top_k": strategy_view(spec).get("signal", {}).get("top_k"),
                }
            )

        result = pl.DataFrame(rows)
        if parents is not None:
            wanted = {(str(h), str(a), k) for h, a, k in parents}
            result = result.filter(
                pl.struct("prediction_hash", "allocator", "top_k").map_elements(
                    lambda r: (r["prediction_hash"], r["allocator"], r["top_k"]) in wanted,
                    return_dtype=pl.Boolean,
                )
            )
            if result.is_empty():
                return result

        # 计算基线：用来衡量风险覆盖层的无覆盖 Sharpe。若范围覆盖整个注册表（未固定到某个预测），
        # 则取资产配置阶段的最高 Sharpe——这是覆盖层附加在配置器上的常规流水线。若比较范围固定到承载预测
        # （例如 nasdaq 的信号阶段槽位集成，它没有资产配置阶段），
        # 基线则取该承载预测的信号和资产配置记录中自身的无覆盖 Sharpe；否则注册表范围内资产配置阶段的最大值
        # 会返回一个无关的全资产池策略。
        baseline_stage_clause = (
            "b.stage = 'allocation'"
            if prediction_hash is None
            else "b.stage IN ('signal', 'allocation')"
        )
        baseline_df = self._query(
            f"""
            SELECT
                bm.sharpe,
                b.prediction_hash,
                b.spec_json,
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

        if baseline_df.is_empty():
            return result.with_columns(
                pl.lit(None).cast(pl.Float64).alias("baseline_sharpe"),
                pl.lit(None).cast(pl.Float64).alias("sharpe_delta"),
            ).sort("sharpe", descending=True)

        # 覆盖层的父项，是相同预测、相同配置器和相同集中度下不带覆盖层的运行。这三项缺一不可：若使用整个注册表
        # 的单一最大值，就会让每个覆盖层承担自身资产配置与注册表中最佳配置之间的差距；即使去掉 `top_k`，
        # 仍有多个不同父项共用一个键，而它们中的最大值并不是该覆盖层实际修改的运行。
        parents = (
            baseline_df.with_columns(
                pl.col("spec_json")
                .map_elements(
                    lambda js: (
                        strategy_view(_parse_spec(js) or {})
                        .get("allocation", {})
                        .get("method", "equal_weight")
                    ),
                    return_dtype=pl.String,
                )
                .alias("allocator"),
                pl.col("spec_json")
                .map_elements(
                    lambda js: strategy_view(_parse_spec(js) or {}).get("signal", {}).get("top_k"),
                    return_dtype=pl.Int64,
                )
                .alias("top_k"),
            )
            .group_by("prediction_hash", "allocator", "top_k")
            .agg(pl.col("sharpe").max().alias("baseline_sharpe"))
        )
        result = result.join(parents, on=["prediction_hash", "allocator", "top_k"], how="left")
        result = result.with_columns(
            (pl.col("sharpe") - pl.col("baseline_sharpe")).alias("sharpe_delta")
        )
        return result.sort("sharpe", descending=True)

    # -----------------------------------------------------------------
    # fold_performance：逐折回测指标
    # -----------------------------------------------------------------

    def fold_performance(self, backtest_hash: str) -> pl.DataFrame:
        """单次回测逐折计算的指标（Sharpe、max_dd 等）。

        参数
        ----------
        backtest_hash : str
            完整的回测哈希或其前缀。

        返回值
        -------
        pl.DataFrame
            列：fold_id, sharpe, cagr, max_drawdown, volatility,
            total_return, n_days, ...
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

        # 移除内部列；结果已经是宽表形式。
        drop_cols = [c for c in ["backtest_hash", "computed_at"] if c in df.columns]
        if drop_cols:
            df = df.drop(drop_cols)
        return df.sort("fold_id")

    # -----------------------------------------------------------------
    # ic_sharpe_scatter：逐折 IC 与回测 Sharpe 的关系
    # -----------------------------------------------------------------

    def ic_sharpe_scatter(
        self,
        stage: str = "signal",
        *,
        top_n: int = 10,
    ) -> pl.DataFrame:
        """将逐折预测 IC 与逐折回测 Sharpe 联接。

        用于进行经验性基本定律检验：在折级别绘制 IC 与已实现 Sharpe 的关系，观察更好的预测是否带来更高的
        投资组合收益。

        参数
        ----------
        stage : str
            用于筛选回测的流水线阶段。
        top_n : int
            要纳入的回测数量，按摘要 Sharpe 排序取前若干项。

        返回值
        -------
        pl.DataFrame
            列：source, fold_id, ic, sharpe, cagr, max_drawdown
        """
        # 获取此阶段排名靠前的回测
        top = self.best(stage=stage, top_n=top_n)
        if top.is_empty():
            return pl.DataFrame()

        rows = []
        for row in top.iter_rows(named=True):
            b_hash = row["backtest_hash"]
            p_hash = row["prediction_hash"]
            source = row.get("source", b_hash[:8])

            # 获取回测逐折指标（宽表形式）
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

            # 移除内部列
            drop_cols = [c for c in ["backtest_hash", "computed_at"] if c in bt_wide.columns]
            if drop_cols:
                bt_wide = bt_wide.drop(drop_cols)

            # 获取预测逐折指标（IC，宽表形式）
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

        # 选择核心列（其他列也可用，但重要性较低）
        cols = ["source", "fold_id"]
        for c in ["ic", "sharpe", "cagr", "max_drawdown", "volatility", "n_days"]:
            if c in result.columns:
                cols.append(c)

        return result.select(cols).sort("source", "fold_id")

    # -----------------------------------------------------------------
    # backfill_fold_metrics：为现有回测计算逐折指标
    # -----------------------------------------------------------------

    def backfill_fold_metrics(
        self,
        stage: str = "signal",
        *,
        label: str,
        limit: int = 0,
    ) -> int:
        """为现有回测计算并保存逐折指标。

        找出指定阶段中存在 daily_returns.parquet、但尚无 backtest_fold_metrics 记录的回测，然后计算并注册
        折级表现指标。

        参数
        ----------
        stage : str
            要回填的流水线阶段。
        label : str
            必需的标签名称，同时用于选择记录和计算折边界。
        limit : int
            要处理的回测数量上限（0 = 全部）。

        返回值
        -------
        int
            已回填的回测数量。
        """
        from case_studies.utils.registry import (
            compute_backtest_fold_metrics,
            register_backtest_fold_metrics,
        )

        # 查找缺少逐折指标的回测
        df = self._query(
            """
            SELECT b.backtest_hash
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = ?
              AND t.label = ?
              AND b.backtest_hash NOT IN (
                  SELECT DISTINCT backtest_hash FROM backtest_fold_metrics
              )
            """,
            (stage, label),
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
    # search_context：某阶段的分布统计
    # -----------------------------------------------------------------

    def search_context(
        self,
        stage: str = "signal",
        *,
        prediction_hashes: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        """统计指定阶段所有回测的分布特征。

        量化搜索风险：相对于完整扫描，冠军结果有多突出？

        参数
        ----------
        prediction_hashes : sequence of str, optional
            将扫描范围限制为这些预测身份。此时试验数量及冠军所处的分布，都对应实际生成该候选短名单的样本。

        返回值
        -------
        dict
            键：total, median_sharpe, mean_sharpe, p90_sharpe,
            champion_sharpe, champion_source, champion_percentile,
            pct_positive
        """
        scope_sql = ""
        scope_params: tuple[str, ...] = ()
        coverage_sql = full_coverage_prediction_sql("p", "t", "pm")
        if prediction_hashes is not None:
            placeholders = ", ".join("?" for _ in prediction_hashes)
            scope_sql = f" AND p.prediction_hash IN ({placeholders})"
            coverage_sql = full_coverage_prediction_sql(
                "p",
                "t",
                "pm",
                population_subquery="SELECT value FROM json_each(?)",
            )
            scope_params = (json.dumps(list(prediction_hashes)), *prediction_hashes)
        df = self._query(
            f"""
            SELECT
                bm.sharpe,
                t.family || '/' || COALESCE(t.config_name, 'default') AS source
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE b.stage = ?
              AND p.split != 'holdout'
              {coverage_sql}
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              {scope_sql}
            """,
            (stage, *scope_params),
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
    # champion_lineage：贯穿所有阶段的固定路径
    # -----------------------------------------------------------------

    def champion_lineage(self, prediction_hash: str) -> dict[str, dict]:
        """沿 signal -> allocation -> cost -> risk 的固定路径。

        对每个阶段，返回此 ``prediction_hash`` 对应的最佳回测及其 spec 注释（allocator、top_k、cost_bps、
        risk_type）。

        返回值
        -------
        dict[str, dict]
            以 stage 为键。每个值包含：sharpe, cagr, max_drawdown,
            backtest_hash 及阶段专属字段。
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
            ORDER BY bm.sharpe DESC, b.backtest_hash ASC
            """,
            (prediction_hash,),
        )
        if df.is_empty():
            return {}

        result: dict[str, dict] = {}
        stage_order = list(STAGE_SEQUENCE)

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

            # 从 spec_json 提取阶段专属注释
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

            # 保留用于定义阶段的区块，以便调用方检查后续阶段的记录是否确实基于此记录构建。`champion_lineage` 会分别
            # 选出每个阶段的最佳回测，因此两个记录可能是同级项，而不是父子项；参见 `stage_carrier_blocks`。
            entry["_strategy"] = strategy
            result[stage_name] = entry

        return result

    # -----------------------------------------------------------------
    # concentration_curve：指定阶段的 Sharpe 与 top_k 关系
    # -----------------------------------------------------------------

    def concentration_curve(
        self, prediction_hash: str, *, stage: str | tuple[str, ...] = "allocation"
    ) -> pl.DataFrame:
        """展示给定预测在一个或多个阶段的 Sharpe 与 top_k 的关系。

        展示组合集中度如何影响表现；通常比单独比较配置器更能指导行动。

        参数
        ----------
        stage : str or tuple of str, default ``"allocation"``
            要读取的回测阶段。**请在调用处明确指定。** 对大多数输入而言，默认值不正确，也不能通过选另一个阶段来
            修正：基线扫描的入场方案位于 **signal** 阶段；与配置器菜单组合后，则位于 **allocation** 阶段，
            两者对应不同的样本总体。2026-09-14 统计：etfs 的 606 个预测中有 585 个，
            sp500_equity_option_analytics 的 1,007 个中有 953 个，nasdaq100_microstructure 的 744 个中有 734 个，
            us_firm_characteristics 的 569 个中有 539 个，在 signal 阶段有记录，而在 allocation 阶段没有记录。

            保留该默认值而未移除，只因为删除它会修改目前无法重新运行的已渲染笔记本。仓库中的每个调用点都会指定
            阶段；因此现在只有尚未读过此说明的新调用方才会用到该默认值。同一缺陷还重复出现了两次。

        返回值
        -------
        pl.DataFrame
            列：top_k, allocator, sharpe, max_drawdown, cagr

        抛出异常
        ------
        ValueError
            当该预测已有回测，但指定阶段没有回测时抛出。空数据框无法说明扫描是从未运行，还是在其他阶段运行；
            这两种情况需要不同的处理。
        """
        stages = (stage,) if isinstance(stage, str) else tuple(stage)
        placeholders = ", ".join("?" for _ in stages)
        df = self._query(
            f"""
            SELECT
                b.spec_json,
                bm.sharpe,
                bm.max_drawdown,
                bm.cagr
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE b.prediction_hash = ?
              AND b.stage IN ({placeholders})
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """,
            (prediction_hash, *stages),
        )
        if df.is_empty():
            self._refuse_if_the_curve_is_at_another_stage(prediction_hash, stages)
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

    def _refuse_if_the_curve_is_at_another_stage(
        self, prediction_hash: str, stages: tuple[str, ...]
    ) -> None:
        """当该预测已有回测、但指定阶段没有回测时抛出异常。"""
        elsewhere = self._query(
            "SELECT stage, COUNT(*) AS n FROM backtest_runs "
            "WHERE prediction_hash = ? GROUP BY stage ORDER BY n DESC",
            (prediction_hash,),
        )
        if elsewhere.is_empty():
            return
        held = {row["stage"]: row["n"] for row in elsewhere.iter_rows(named=True)}
        if set(held) & set(stages):
            return
        counted = ", ".join(f"{name}: {n}" for name, n in held.items())
        raise ValueError(
            f"no concentration curve at stage {list(stages)} for prediction "
            f"{prediction_hash[:12]} in {self.case_study}, which has backtests at "
            f"{counted}. The entry-scheme sweep that varies top_k runs at the signal "
            "stage; pass stage='signal' to read it."
        )

    # -----------------------------------------------------------------
    # repr 表示形式
    # -----------------------------------------------------------------

    def __repr__(self) -> str:
        counts = self.summary()
        total = sum(counts.values())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        return f"BacktestExplorer('{self.case_study}', {total} runs: {parts})"
