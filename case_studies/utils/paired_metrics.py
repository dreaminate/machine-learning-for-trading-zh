"""计算并登记各案例研究的 ``backtest_paired_metrics`` 表。

此模块在仓库内承载成对自助法结果的生成逻辑，由策略分析笔记本（``NN_strategy_analysis.py``）运行。即使读者从未运行第 20 章，也能因此得到已填充的
``backtest_paired_metrics`` 表。该表用于呈现 §2（阶段转换瀑布图）、§6（留出集衰减及留出集与基准的比较）和 §7（基准感知诊断），无需在笔记本中重复
计算自助法。

该逻辑逐字提取自 ``20_strategy_synthesis/01_aggregate_synthesis.py`` 中的两个生成循环；唯一变化是将各案例研究的筛选配置（标签限制、阶段固定、载体
固定、频率）作为参数传入，而不再读取 Ch20 模块全局变量，因此每个案例研究都可独立运行。之后第 20 章的汇总程序可逐个案例调用此函数，成为纯读取程序。

每个案例研究会生成六种配对：

1. signal rank-1（整体） ↔ equal-weight（整体）
2. 跨阶段 rank-1 留出集 ↔ equal-weight（留出窗口）
3. 同一血缘的留出集 rank-1 ↔ 验证集 rank-1（窗口互不重叠）
4. allocation rank-1 ↔ signal rank-1（同一窗口，阶段转换）
5. 成本敏感性 rank-1 ↔ allocation rank-1（同一窗口）
6. risk-overlay rank-1 ↔ 成本敏感性 rank-1（同一窗口）

所有配对都使用成对平稳区块自助法（``compute_paired_uncertainty``）；第 3 对使用各窗口独立抽样（``compute_independent_diff_uncertainty``），因为两个
窗口没有共同观测值，无法构造可供配对的差值序列。窗口互不重叠意味着无法配对；这并不意味着两个 Sharpe 相互独立。返回的区间针对两个窗口之间的差值校准，
而不是针对策略在两个窗口中都具有同一个优势。具体测量口径见该函数。
"""

from __future__ import annotations

import json
import sqlite3
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from case_studies.utils.analytics import DISPLAY_NAMES
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_returns
from case_studies.utils.notebook_contracts import degenerate_prediction_hashes
from case_studies.utils.registry.registration import register_paired_metrics
from case_studies.utils.strategy_analysis import (
    is_refit_of,
    training_run_fitted_for_the_holdout,
)
from case_studies.utils.uncertainty import (
    SIGNAL_BASELINE_BY_CASE_STUDY,
    STAGE_SEQUENCE,
    CarrierScope,
    EntireRegistry,
    NoCarrier,
    PredictionScope,
    compute_independent_diff_uncertainty,
    compute_paired_uncertainty,
    descends_from,
    joint_returns,
)
from utils.paths import get_case_study_dir

# 跨阶段 rank-1 汇集阶段，与 strategy_analysis.SELECTION_STAGES 保持一致。
_PAIRED_STAGES = ("signal", "allocation", "risk_overlay")


def _min_paired_n(ppy: int) -> int:
    """按频率调整成对自助法稳定性所需的最短序列长度。

    约 21 个观测值的下限是按日频设定的（约一个月的观测数）。月频案例研究（例如 ``us_firm_characteristics``）按设计只有约 12 个留出观测值，
    而 ``compute_paired_uncertainty`` 在 n=12 时也能正常运行。按 ``ppy`` 缩放下限，避免月频或周频案例研究被按日频调定的门槛挡住。
    """
    if ppy <= 12:  # 月频
        return 6
    if ppy <= 52:  # 周频
        return 12
    return 21  # 日频 / 8h / 日内


# 两个案例研究的规范策略固定在级联的一个阶段，
# 与 `20_strategy_synthesis/01_aggregate_synthesis.py::_CLUSTER_RUNG_RESTRICTIONS` 一致。
# 此处也保留这些固定条件，因为案例研究自己的策略分析笔记本必须在
# 不导入章节代码的情况下执行相同筛选；若两处定义不一致，
# `tests/test_rung_pins_match_chapter_20.py` 会失败。
#
# sp500_options：rung-1（mid-to-mid bps）和 rung-2（full-universe HTM）都带有
# `universe_filter="full"`，因此仅按样本空间筛选会让 `ORDER BY sharpe DESC
# LIMIT 1` 自由选取当前数据中 Sharpe 较高的阶段。固定条件将样本空间与 `exit_at_max_days` 组合，
# 使 rank-1 行结果确定且与 HTM 逻辑一致。
#
# nasdaq100_microstructure：在主标签上执行的 cost-feasible 扫描，依据任一注册表都能满足的设计属性匹配，
# 并在打开留出集之前选定。
#
# 固定条件过去也指定 `family == "ensemble"`。均值预测 ensemble 之所以存在，
# 是因为该案例研究中的单模型基准不值得报告；但如今情况已变。
# 2026-09-14 在 cost-feasible 候选池上的测量显示，
# `deep_learning/nlinear` 在 `fwd_ret_15m` 上达到 +2.300，
# 而 ensemble 为 +0.566。因此固定到 ensemble 会让所有成对比较
# 都以候选池中最弱的结果为锚点。family 条件已移除；ensemble 行仍留在注册表中、仍可被选，
# 只是不再是固定条件唯一能选的对象。
#
# 标签也是固定条件的一部分（过去并非如此）；family 条件移除后，标签条件承担了更多作用。
# 候选池跨越四个已声明标签，因此仅按样本空间筛选会让
# `ORDER BY sharpe DESC
# LIMIT 1` 自由地在标签间选择——`fwd_dir_15m` 达到 +2.416，高于主标签的最佳值——rank-1 阶段便会无提示地转到该案例研究未重点呈现的标签上。
# 固定条件若漏掉某个维度，就会静默地沿该维度进行选择。
#
# 本书在该案例研究中使用 `fwd_ret_15m`：表 11.6
# (`NASDAQ-100 15m | fwd_ret_15m`)、第 12 章案例研究表格中的 (`15 minutes | forward
# return`) 以及第 13 章中的 (`15 minutes | NLinear`) 均如此。`config/setup.yaml::labels.primary`
# 也作相同声明，`tests/test_rung_pin_label.py` 会断言两处保持一致。
RUNG_PINS: dict[str, dict] = {
    "sp500_options": {
        "predicate": (pl.col("universe_filter") == "liquid") & pl.col("exit_at_max_days").is_null(),
        "universe_filter": "liquid",
        "exit_at_max_days": None,
    },
    "nasdaq100_microstructure": {
        "predicate": (pl.col("universe_filter") == "cost_feasible")
        & (pl.col("label") == "fwd_ret_15m"),
        "universe_filter": "cost_feasible",
        "exit_at_max_days": None,
        # 为无法接收 polars 表达式的 SQL 路径提供相同谓词。
        "label": "fwd_ret_15m",
    },
}


def rung_for(cs: str) -> dict | None:
    """返回该案例研究固定使用的阶段；未固定时返回 None。"""
    return RUNG_PINS.get(cs)


def _best_for_rung(
    explorer: BacktestExplorer,
    stage: str,
    rung: dict | None,
    top_n: int = 2000,
    prediction_hashes: list[str] | None = None,
) -> pl.DataFrame:
    """调用 ``explorer.best`` 获取某阶段的结果，并确保行数足以保留固定筛选项。

    ``best()`` 会在 Python 中从 ``spec_json`` 读取 ``universe_filter``，然后按 ``top_n`` 截断；之后才会运行 ``_apply_rung_restriction``。对于
    nasdaq，固定的 cost-feasible 载体排名低于 full-universe 的样本内最大值，因此较小的 ``top_n`` 会在应用谓词前先将其截掉，导致固定筛选静默地选不到
    任何内容——更糟时则会选中剩余行中排名最高、但并非目标载体的行。

    因此，固定阶段的案例研究会请求所有行；``best`` 现在用 ``top_n=0`` 表示这一点。此前传入的是字面数值一百万，直到 ``sweep_config.top_n_cap`` 将
    0 定义为不设上限；超过一百万行的群体此前会被截断，而不是拒绝。

    Ch20 用相同的扩展逻辑（`_best_pinned`）解决此问题；提取到本模块时漏掉了这项处理。因此，此处每个固定筛选都必须通过本助手函数，而不能直接调用
    ``explorer.best``。
    """
    return explorer.best(
        stage=stage,
        top_n=0 if rung is not None else top_n,
        prediction_hashes=prediction_hashes,
    )


def _apply_rung_restriction(df: pl.DataFrame, rung: dict | None) -> pl.DataFrame:
    """若已配置固定阶段，则按该案例研究的固定阶段筛选 ``df``。

    若 ``rung`` 为 None，则原样返回输入。该辅助函数依赖 ``BacktestExplorer.best()`` 始终输出 ``universe_filter`` 和 ``exit_at_max_days`` 两列；
    若未来架构回归导致列缺失，polars ``filter`` 会因找不到列而报错，而不会静默地让 rank-1 筛选退回跨阶段的最大值。
    """
    if rung is None or df.is_empty():
        return df
    return df.filter(rung["predicate"])


def _benchmark_returns_from_artifact(
    cs: str, label: str, period: str = "overall"
) -> tuple[str, pl.DataFrame, str] | None:
    """解析 ``(cs, label)`` 对应的侧产物等权重基准。

    该基准是由 ``scripts/compute_vectorized_ew_benchmark.py`` 生成的每日 MTM 等权重参考序列，持久化于
    ``case_studies/{cs}/benchmark/{label}.parquet``。每个 (cs, label) 只有一种明确的方法。``period`` 用于选择窗口片段（``"overall"`` 或
    ``"holdout"``）。在这两个时段中，分类标签都会回退到相应的 ``fwd_ret_*`` 产物。

    产物缺失时返回 ``None``；否则返回 ``(synthetic_hash, returns_df, resolved_label)``。``synthetic_hash`` 是确定性标识符，可安全地用作
    ``backtest_paired_metrics`` 的主键列（``benchmark_hash`` 没有外键）。
    """
    df = load_benchmark_returns(cs, label, period=period)
    bench_label = label
    if df.is_empty() or "ew_return" not in df.columns:
        fallback = None
        for prefix in ("fwd_class_", "fwd_dir_", "fwd_tb_", "fwd_carry_"):
            if label.startswith(prefix):
                fallback = "fwd_ret_" + label[len(prefix) :]
                break
        if fallback is None:
            return None
        df = load_benchmark_returns(cs, fallback, period=period)
        if df.is_empty() or "ew_return" not in df.columns:
            return None
        bench_label = fallback
    suffix = "" if period == "overall" else f":{period}"
    bench_hash = f"side_ew:{cs}:{bench_label}{suffix}"
    return (
        bench_hash,
        df.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col("ew_return").cast(pl.Float64).alias("ret"),
        ),
        bench_label,
    )


def _aligned_returns(cs: str, h: str) -> pl.DataFrame | None:
    """读取并规范化回测的日收益；列为 ``[timestamp, ret]``。"""
    parquet = get_case_study_dir(cs) / "run_log" / "backtest" / h / "daily_returns.parquet"
    if not parquet.exists():
        return None
    df = pl.read_parquet(parquet)
    ret_col = next(
        (c for c in ("daily_return", "ret", "return", "value") if c in df.columns),
        df.columns[-1],
    )
    ts_col = next(
        (c for c in ("timestamp", "date", "datetime") if c in df.columns),
        df.columns[0],
    )
    return df.select(
        pl.col(ts_col).cast(pl.Date).alias("timestamp"),
        pl.col(ret_col).cast(pl.Float64).alias("ret"),
    )


def _full_strategy_spec_from_backtest(db: sqlite3.Connection, bt_hash: str) -> dict | None:
    """从 ``bt_hash`` 对应的 spec_json 中提取完整策略 spec 字典（signal + allocation + risk）。若没有对应行，或 signal 没有 ``method`` 字段，则返回 None。

    回测的载体由 (signal, allocation, risk) 元组构成。验证集与留出集配对时固定完整 spec，才能确保比较口径一致；若只固定 signal，MAX(sharpe)
    可能会选出 allocation 或 risk overlay 与验证集 rank-1 不同的留出行。
    """
    row = db.execute(
        "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
        (bt_hash,),
    ).fetchone()
    if not row:
        return None
    strat = json.loads(row[0]).get("strategy", {})
    sig = strat.get("signal", {})
    if not sig.get("method"):
        return None
    alloc = strat.get("allocation") or {}
    risk = strat.get("risk") or {}
    return {
        "signal": {
            "method": sig.get("method"),
            "top_k": sig.get("top_k"),
            "percentile": sig.get("percentile"),
        },
        "allocation": {
            "method": alloc.get("method"),
            "top_k": alloc.get("top_k"),
            "long_short": alloc.get("long_short"),
        },
        "risk": {
            "name": risk.get("name"),
        },
    }


def _full_strategy_clauses(spec: dict | None) -> tuple[list[str], list[object]]:
    """构造 SQL WHERE 子句及参数，将回测行固定到完整策略 spec（signal + allocation + risk）。spec 为 None 时返回空列表。

    固定完整 spec 后，对候选留出回测取 ``MAX(sharpe)`` 时就不会选出与验证集载体使用不同分配器或 risk overlay 的行；验证集到留出集的配对会在完整流程
    配置上保持可比，而不只比较 signal。
    """
    if not spec:
        return [], []
    clauses: list[str] = []
    params: list[object] = []

    sig = spec.get("signal") or {}
    method = sig.get("method")
    if method is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') = ?")
        params.append(method)
    top_k = sig.get("top_k")
    if top_k is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.top_k') IS NULL")
    else:
        clauses.append("CAST(json_extract(b.spec_json, '$.strategy.signal.top_k') AS INTEGER) = ?")
        params.append(int(top_k))
    pct = sig.get("percentile")
    if pct is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.percentile') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.signal.percentile') AS REAL) = ?"
        )
        params.append(float(pct))

    alloc = spec.get("allocation") or {}
    am = alloc.get("method")
    if am is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') = ?")
        params.append(am)
    ak = alloc.get("top_k")
    if ak is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.top_k') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.top_k') AS INTEGER) = ?"
        )
        params.append(int(ak))
    als = alloc.get("long_short")
    if als is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.long_short') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.long_short') AS INTEGER) = ?"
        )
        params.append(int(bool(als)))

    risk = spec.get("risk") or {}
    risk_name = risk.get("name")
    if risk_name is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') = ?")
        params.append(risk_name)

    return clauses, params


@cache
def _retired_prediction_hashes(cs: str) -> frozenset[str]:
    """返回后续一代在任一 split 上退役的全部预测身份。

    退役状态按成员记录在*验证集*群体中，而预测身份包含 split，因此已退役的验证哈希不会等于其留出集同伴，也无法直接筛除后者。两个 split 中标识同一模型
    状态的字段是训练运行及其评分所用的检查点，因此此处沿该键扩展已记录集合。

    按成员而非按运行处理：若群体迁移了某运行的一个检查点、但保留另一个检查点，则只退役一个检查点，未迁移的同伴仍是当前版本。

    此处使用 ``superseded_members_at`` 而不是 ``superseded_members``，因为后者需要 ``Study``；每条 ``Study.open`` 分支都会以
    ``activate()`` 结束，后者会清除 ``ML4T_OUTPUT_DIR``，并把预览或隔离工作区重新指向已发布的注册表，从而查询到与此处查询不同的注册表。
    """
    from case_studies.research.population import superseded_members_at

    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return frozenset()
    recorded = superseded_members_at(case_dir, member_kind="prediction")
    if not recorded:
        return frozenset()

    db = sqlite3.connect(str(db_path))
    try:
        rows = db.execute(
            "SELECT prediction_hash, training_hash, checkpoint_kind, checkpoint_value "
            "FROM prediction_sets"
        ).fetchall()
    finally:
        db.close()
    retired_states = {
        (training_hash, checkpoint_kind, checkpoint_value)
        for prediction_hash, training_hash, checkpoint_kind, checkpoint_value in rows
        if prediction_hash in recorded
    }
    return frozenset(
        prediction_hash
        for prediction_hash, training_hash, checkpoint_kind, checkpoint_value in rows
        if (training_hash, checkpoint_kind, checkpoint_value) in retired_states
    )


def _val_rank1_carrier(
    cs: str,
    explorer: BacktestExplorer,
    *,
    label_restriction: frozenset[str] | None,
    rung: dict | None,
    prediction_hashes: list[str] | None = None,
    retired_hashes: frozenset[str] | None = None,
) -> dict | None:
    """返回 ``cs`` 的验证集 rank-1 *完整策略* spec：遍历 signal、allocation、risk_overlay 阶段的验证回测，按 Sharpe 从高到低依次检查，直到找到
    一个完整 spec 相同的留出集回测。

    若约前 200 名的验证候选中没有符合案例研究标签或固定阶段限制的匹配留出回测，则返回 None。
    """
    cand = pl.concat(
        [
            _best_for_rung(explorer, s, rung, prediction_hashes=prediction_hashes)
            for s in ("signal", "allocation", "risk_overlay")
        ],
        how="diagonal_relaxed",
    )
    if cand.is_empty() or "backtest_hash" not in cand.columns:
        return None
    cand = _eligible_candidates(cs, cand, label_restriction=label_restriction, rung=rung)
    if cand.is_empty():
        return None
    # 此处不要按 prediction_hash 去重——遍历需要保留每个已登记的
    # (signal, allocation, risk_overlay) 元组，以便同一预测结果中 Sharpe 较低的
    # 变体可以作为可比性一致的载体。
    cand = cand.sort("sharpe", descending=True)

    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    db = sqlite3.connect(str(db_path))
    try:
        for i in range(min(cand.height, 200)):
            bt_hash = cand["backtest_hash"][i]
            spec = _full_strategy_spec_from_backtest(db, bt_hash)
            if spec is None:
                continue
            spec_clauses, spec_params = _full_strategy_clauses(spec)
            ho_clauses = ["p.split = 'holdout'"] + spec_clauses
            ho_params: list[object] = list(spec_params)
            # 应用与 `_holdout_lineage_for` 相同的排除条件。若缺少该条件，
            # 已退役的留出行会让当前候选看似合格，遍历便会在此停止；
            # 随后调用会筛掉这条记录并返回空结果，而不会继续检查下一个有效候选。
            # 后者可能确实有留出结果。
            if retired_hashes:
                ho_clauses.append("p.prediction_hash NOT IN (SELECT value FROM json_each(?))")
                ho_params.append(json.dumps(sorted(retired_hashes)))
            if label_restriction:
                placeholders = ",".join("?" for _ in label_restriction)
                ho_clauses.append(f"t.label IN ({placeholders})")
                ho_params.extend(sorted(label_restriction))
            if rung is not None:
                ho_clauses.append(
                    "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
                )
                ho_params.append(rung["universe_filter"])
                if rung["exit_at_max_days"] is None:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
                    )
                else:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?"
                    )
                    ho_params.append(rung["exit_at_max_days"])
            # 探查用于判断当前候选项自身是否有留出结果，
            # 因此会匹配该候选自身的配置和检查点，而不只是策略 spec；同时，
            # 也会执行与 `_holdout_lineage_for` 相同的资格检查。
            #
            # 仅按 spec 筛选时，只要同伴检查点在相同 spec 下有留出结果，遍历就会停止。
            # 随后调用方固定到当前候选，解析器找不到它自己的结果，
            # 案例研究便会报告没有留出结果，尽管后续候选可能有一个。
            # `training_run_fitted_for_the_holdout` 是另一部分：在验证折上拟合的模型
            # 也可能在留出窗口发布预测，因此 split 加上非空 Sharpe
            # 并不能证明某行是留出结果；这一条件也无法用 SQL 表达。
            carrier_row = db.execute(
                """
                SELECT t.family, t.config_name, t.label,
                       p.checkpoint_value, p.checkpoint_kind
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (cand["prediction_hash"][i],),
            ).fetchone()
            if carrier_row is None:
                continue
            probe_rows = db.execute(
                f"""
                SELECT t.spec_json FROM prediction_sets p
                JOIN training_runs t ON p.training_hash = t.training_hash
                JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                     AND b.stage IN ('signal','allocation','risk_overlay','holdout')
                JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                WHERE {" AND ".join(ho_clauses)}
                  AND t.family = ?
                  AND t.config_name = ?
                  AND t.label = ?
                  AND p.checkpoint_value IS ?
                  AND p.checkpoint_kind IS ?
                  AND bm.sharpe IS NOT NULL
                """,
                ho_params + list(carrier_row),
            ).fetchall()
            if any(training_run_fitted_for_the_holdout(probe[0]) for probe in probe_rows):
                return {"spec": spec, "prediction_hash": cand["prediction_hash"][i]}
    finally:
        db.close()
    return None


def _holdout_lineage_for(
    cs: str,
    leader_label: str,
    strategy_spec: dict | None = None,
    *,
    label_restriction: frozenset[str] | None,
    rung: dict | None,
    prefer_prediction_hash: str | None = None,
    retired_hashes: frozenset[str] | None = None,
) -> dict | None:
    """为该案例研究中 Sharpe 最高的已登记留出回测返回 ``{backtest_hash, prediction_hash, family, config_name, label}``，遵循各案例研究的聚类限制，
    **但不**遵循 leader 的标签。

    SQL 有意不使用 ``leader_label``，保留此参数是为了与 ``_val_backtest_for_lineage`` 的调用形式对称。这里返回留出回测*自身*的标签，供调用方与相同标签的
    基准配对（当 ``generate_holdout`` 的退化回退接受了另一标签的候选项时，该标签可能与验证集 rank-1 不同）。

    若提供 ``strategy_spec``，留出候选会限定为与验证集 rank-1 载体使用相同完整 (signal, allocation, risk) 元组的回测，从而使验证集与留出集的比较口径
    保持一致。
    """
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None

    clauses = ["p.split = 'holdout'"]
    params: list[object] = []
    if label_restriction:
        placeholders = ",".join("?" for _ in label_restriction)
        clauses.append(f"t.label IN ({placeholders})")
        params.extend(label_restriction)
    if rung is not None:
        clauses.append(
            "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
        )
        params.append(rung["universe_filter"])
        if rung["exit_at_max_days"] is None:
            clauses.append(
                "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
            )
        else:
            clauses.append("json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?")
            params.append(rung["exit_at_max_days"])
    if retired_hashes:
        # ``_retired_prediction_hashes`` 会将已记录的验证集退役状态扩展到
        # 共享训练运行和检查点的留出行，
        # 因此此处按该行实际具有的身份进行筛选。
        #
        # 这会筛到由同一训练模型评分的留出行。
        # 规范的*重新拟合*结果会登记自己的训练哈希，与已退役的验证身份没有共同键；
        # 实测发现，此处任何注册表中的留出训练 spec 都不引用验证身份，
        # 因此没有可供连接的字段。
        #
        # 阻止已退役载体进入留出集的是上游逻辑：
        # `strategy_analysis.resolve_canonical_rank1_lineage` 只对已发布成员排名，
        # 因此此后创建的重新拟合必然源自有效载体。
        # 此前写入的留出行是旧筛选方式遗留的过时产物，
        # 会重新生成。
        clauses.append("p.prediction_hash NOT IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(sorted(retired_hashes)))
    spec_clauses, spec_params = _full_strategy_clauses(strategy_spec)
    clauses.extend(spec_clauses)
    params.extend(spec_params)
    where_sql = " AND ".join(clauses)

    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        # 同一血缘优先：给定验证集 rank-1 自身的预测
        # 集合，优先选择共享其训练模型和检查点的留出结果。
        # 二者都从这里的同一行读取，而不作为两个独立参数传入，
        # 因为调用方若传入训练哈希、却漏掉检查点，
        # 就会在看似正确的情况下重新引入该缺陷。
        #
        # 必须固定检查点，因为同一训练模型会为每个声明的检查点登记一个
        # 预测集，而它们共享相同的策略 spec；
        # 因此仅使用训练哈希时，每个检查点都会留下一个无法区分的候选项。
        # 此分支写入的哈希会成为 ``val_rank1_self`` 配对存储使用的哈希，
        # 并由 ``select_holdout_self_backtest`` 读回，因此二者必须一致。
        # 按 ``backtest_hash`` 而非 Sharpe 排序，
        # 确保选择不受留出表现影响。
        if prefer_prediction_hash is not None:
            carrier = db.execute(
                """
                SELECT t.family, t.config_name, t.label,
                       p.checkpoint_value, p.checkpoint_kind, t.spec_json
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (prefer_prediction_hash,),
            ).fetchone()
            if carrier is not None:
                carrier_spec_json = carrier["spec_json"]
                carrier_key = list(carrier)[:5]
                # 按已声明的配置匹配，而不是按载体的训练哈希匹配。
                # 正确生成的留出预测会带有新的训练身份——即同一配置
                # 在留出折上重新拟合所得的身份——因此若按验证集训练哈希匹配，
                # 找到的只会是用验证集拟合模型评分的留出结果。
                # ``select_holdout_self_backtest`` 会读回此分支写入的哈希，
                # 以构建 ``val_rank1_self`` 配对，因此两处必须使用相同规则。
                # 这样才会应用相同的限制。
                rows_ = db.execute(
                    f"""
                    SELECT t.family, t.config_name, t.label,
                           p.prediction_hash, b.backtest_hash, t.spec_json
                    FROM prediction_sets p
                    JOIN training_runs t ON p.training_hash = t.training_hash
                    JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                         AND b.stage IN
                                             ('signal','allocation','risk_overlay','holdout')
                    JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                    WHERE {where_sql}
                      AND t.family = ?
                      AND t.config_name = ?
                      AND t.label = ?
                      AND p.checkpoint_value IS ?
                      AND p.checkpoint_kind IS ?
                    ORDER BY b.backtest_hash
                    """,
                    params + carrier_key,
                ).fetchall()
                # 指定载体会固定配置和检查点，通常只剩一个候选项。
                # 但这并非必然：一个预测集可能对应多条回测，
                # 例如不同策略 spec 下的 replay，或共享该留出预测的实验分配器；
                # 这些记录都会一同通过当前筛选；
                # 若按 `backtest_hash` 顺序返回第一条，
                # 该选择就没有依据载体所确定的任何信息，
                # 正是下方未固定分支拒绝的同一问题；
                # 因此这里也拒绝，而非只在调用方恰好未固定载体时拒绝。
                # 结果必须是为留出集拟合的模型，且必须是此 spec 的重新拟合。
                # 查询筛选的四列是配置的名称，名称会在不同代际间复用——
                # 研究特征变化后重新拟合时，新运行仍携带与旧运行相同的
                # family、config_name、label 和 checkpoint。
                # 当前注册表中，fx_pairs 有 144 组配置，跨越不止一代特征产物；
                # etfs 有 10 组。因此若没有第二个条件，
                # 用研究已不再发布的特征拟合的留出结果
                # 可能成为唯一满足宽泛条件的候选项，
                # 并被报告为该载体自己的留出结果。
                eligible = [
                    candidate
                    for candidate in rows_
                    if training_run_fitted_for_the_holdout(candidate["spec_json"])
                    and is_refit_of(candidate["spec_json"], carrier_spec_json)
                ]
                if len({candidate["backtest_hash"] for candidate in eligible}) > 1:
                    raise ValueError(
                        f"{len(eligible)} holdout backtests match the pinned carrier "
                        f"{prefer_prediction_hash} for {cs} - same configuration, same "
                        "checkpoint, same strategy. Choosing between them would rank the "
                        "holdout on its own result. Retire the replays that are not this "
                        "study's holdout, so one candidate remains."
                    )
                if eligible:
                    resolved = dict(eligible[0])
                    resolved.pop("spec_json")
                    return resolved
            # 指定载体却没有合格的留出结果，本身就是答案，
            # 而不是继续查找其他结果的理由。
            # 以前若继续执行下方未固定的查询，固定条件就只成了偏好：所选检查点没有留出结果，
            # 但同伴检查点有时，回退查询会返回同伴的结果，
            # 读者看到的表格便会报告一个验证集从未选中的检查点。
            # 不能用更宽松的定义将其视为该载体的留出结果。
            #
            # `carrier is None` 也会进入此处，原因相同：
            # 调用方指定的预测集不在注册表中，
            # “其他某个留出结果”并不比没有结果更合适。
            return None

        # 调用方没有指定载体，因此此处是未固定的回退路径。
        # 这里有两个筛选条件，二者都不可省略。
        #
        # 只有确实为留出集重新拟合的运行才符合资格。
        # 在验证折上拟合的模型可以在留出窗口发布预测，
        # 但无论 Sharpe 多高，都不是留出集结果。
        # 通过筛选的内容还必须是唯一候选项。
        # 到达此处的多个候选无法根据注册表记录进一步区分，
        # 在其中选择就意味着按留出集 Sharpe 进行选择，
        # 即根据评估结果本身做选择，这是本模块必须避免的行为。
        # 拒绝就是答案；调用方应指定验证集载体来解决，
        # 而不应让此函数猜测。
        rows = db.execute(
            f"""
            SELECT DISTINCT t.family, t.config_name, t.label,
                   p.prediction_hash, b.backtest_hash, p.training_hash, t.spec_json
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                 AND b.stage IN ('signal','allocation','risk_overlay','holdout')
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            WHERE {where_sql}
            ORDER BY b.backtest_hash
            """,
            params,
        ).fetchall()
    finally:
        db.close()
    rows = [row for row in rows if training_run_fitted_for_the_holdout(row["spec_json"])]
    if not rows:
        return None
    # 歧义无论如何产生都仍是歧义；此处有三种来源：多个训练模型、
    # 同一训练模型的多个检查点（每个检查点各有一个预测集，且共享策略 spec），
    # 以及一个预测集关联多条回测。
    # 过去只有第一种情况会拒绝；其他两种会退回到 `rows[0]`，
    # 并按 `ORDER BY b.backtest_hash` 选取；该顺序与配置无关，
    # 因此与按 Sharpe 排序一样，会根据留出结果本身作选择。
    if len({row["backtest_hash"] for row in rows}) > 1:
        lineages = {row["training_hash"] for row in rows}
        raise ValueError(
            f"{len(rows)} holdout backtests across {len(lineages)} trained model(s) were "
            f"refitted for the holdout and match the carrier spec for {cs}. Choosing between "
            "them would rank the holdout on its own result. Pass the validation rank-1's "
            "prediction hash as `prefer_prediction_hash`, which pins the configuration and the "
            "checkpoint, so the holdout is resolved from the carrier that was selected rather "
            "than from the holdout scores."
        )
    row = rows[0]
    return {
        k: row[k] for k in ("family", "config_name", "label", "prediction_hash", "backtest_hash")
    }


def _val_backtest_for_lineage(
    cs: str,
    family: str,
    config_name: str,
    label: str,
    *,
    prediction_hashes: list[str] | None = None,
) -> str | None:
    """返回给定 (family, config_name, label) 血缘中 Sharpe 最高的 signal 阶段验证集 backtest_hash；不存在时返回 None。

    用于构建 ``val_rank1_self`` 配对；当留出集重新拟合使用了回退候选项时，这样可确保比较仍处于*同一*血缘内。
    """
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT b.backtest_hash
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                 AND b.stage = 'signal'
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            WHERE p.split = 'validation'
              AND t.family = ?
              AND t.config_name = ?
              AND t.label = ?
              {scope}
            ORDER BY bm.sharpe DESC NULLS LAST
            LIMIT 1
            """.format(
                scope=(
                    " AND p.prediction_hash IN (SELECT value FROM json_each(?))"
                    if prediction_hashes is not None
                    else ""
                )
            ),
            (family, config_name, label)
            + ((json.dumps(list(prediction_hashes)),) if prediction_hashes is not None else ()),
        ).fetchone()
    finally:
        db.close()
    return row[0] if row else None


def _populate_pair(
    cs,
    challenger_hash,
    benchmark_hash,
    benchmark_kind,
    challenger_returns,
    benchmark_returns,
    ppy,
    label,
    *,
    disjoint_windows: bool = False,
    challenger_overlays_baseline: bool = False,
    benchmark_label: str | None = None,
    write_case_dir: Path | None = None,
):
    """计算并登记一条成对指标记录。该 UPSERT 操作具有幂等性。

    对于 ``disjoint_windows=True``（验证集到留出集的衰减），两个窗口分别在其完整区间内执行自助抽样，并根据抽样结果构建差值分布，因为两个窗口没有共同时间戳，
    无法重采样差值序列。这表示两组观测不能配对，而不代表它们相互独立：结果区间涵盖和不涵盖的内容见
    :func:`case_studies.utils.uncertainty.compute_independent_diff_uncertainty`。其他情况下，先按 timestamp 对两个序列做内连接，再对对齐后的差值序列执行
    平稳成对自助法。

    ``challenger_overlays_baseline`` 用于指定 challenger 序列开头一段平坦数据的含义；此处两类配对的解释不同。与等权重基准比较时，challenger 是一项
    独立策略，其收益从第一根 bar 开始，而非从第一个信号开始，因此这些行属于预热期，默认会剔除。比较阶段转换时，challenger 建立在 baseline 之上，二者从同一
    交易时段开始有效；此时 challenger 的平坦收益代表其选择持有的仓位，比较中会保留这些行。见 :func:`case_studies.utils.uncertainty.joint_returns`。
    """
    min_n = _min_paired_n(ppy)
    if disjoint_windows:
        c_arr = challenger_returns.sort("timestamp")["ret"].to_numpy()
        b_arr = benchmark_returns.sort("timestamp")["ret"].to_numpy()
        finite_c = np.isfinite(c_arr)
        finite_b = np.isfinite(b_arr)
        c_arr, b_arr = c_arr[finite_c], b_arr[finite_b]
        if c_arr.size < min_n or b_arr.size < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_disjoint:n_c={c_arr.size},n_b={b_arr.size}",
            }
        n_overlap = min(c_arr.size, b_arr.size)
        paired = compute_independent_diff_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
        )
    else:
        aligned = challenger_returns.join(
            benchmark_returns, on="timestamp", how="inner", suffix="_b"
        )
        if aligned.height < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_overlap:n={aligned.height}",
            }
        c_arr = aligned["ret"].to_numpy()
        b_arr = aligned["ret_b"].to_numpy()
        # 在此处测量，并由 `compute_paired_uncertainty` 在内部应用一次修剪；它会修剪
        # 传入的所有数据。两条规则恰好都能承受重复应用，因此传入已修剪的配对目前仍可运行；
        # 但若某条规则不再幂等，这种做法会静默地产生偏差，
        # 登记为 `n_overlap` 的数值将因此
        # 标示一个自助法实际未用到的样本。
        n_overlap = joint_returns(
            c_arr, b_arr, challenger_overlays_baseline=challenger_overlays_baseline
        )[0].size
        if n_overlap < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_after_coerce:n={n_overlap}",
            }
        paired = compute_paired_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
            challenger_overlays_baseline=challenger_overlays_baseline,
        )

    if not paired:
        return {
            "cs": cs,
            "kind": benchmark_kind,
            "label": label,
            "benchmark_label": benchmark_label if benchmark_label is not None else label,
            "skip": "uncertainty_empty",
        }
    register_paired_metrics(
        cs,
        challenger_hash,
        benchmark_hash,
        paired,
        benchmark_kind=benchmark_kind,
        periods_per_year=ppy,
        case_dir=write_case_dir,
    )
    # 不相交窗口路径：paired 带有 n_c/n_b（每侧转换后的样本量）；应取
    # 最小值，使 n_overlap 反映自助法实际使用的数量。成对路径中，
    # 没有 n_c/n_b，n_overlap 已是 `joint_returns` 之后的长度。
    n_actual = n_overlap
    n_c = paired.get("n_c")
    n_b = paired.get("n_b")
    if n_c is not None and n_b is not None:
        n_actual = int(min(float(n_c), float(n_b)))
    return {
        "cs": cs,
        "kind": benchmark_kind,
        "label": label,
        "benchmark_label": benchmark_label if benchmark_label is not None else label,
        "n_overlap": n_actual,
        "sharpe_diff": paired.get("sharpe_diff"),
        "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
        "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
        "info_ratio": paired.get("info_ratio"),
        "p_value": paired.get("p_value"),
    }


def _drop_retired_generations(cs: str, cand):
    """筛除其发布者已不再发布的候选项。

    本模块的所有排名都会根据注册表中的记录按 `sharpe` 排序；已被替代的一代仍然完整、在其架构版本下仍标记为 `current`，也仍会参与排名。传入已解析的
    `carrier` 只会修正依赖它的配对；第 1 对会独立排名，因此曾由已退役记录胜出，验证集一侧的配对也因此使用了案例研究不再发布的回测。fx_pairs 的测量显示，
    当时的有效载体没有任何 challenger 行，而策略分析笔记本拒绝了缺少证据的结果；该证据其实已登记在退役哈希下。

    两侧都要筛选，因为已退役的一代可能从任一侧进入排名。预测侧的情况不易察觉：若重新拟合没有改变数值，新旧身份下的预测完全相同，Sharpe 也精确到最后一位都
    相同，排序会任意返回其中一条。此处通过 ``_retired_prediction_hashes`` 而不是直接使用已记录集合筛选，因此留出集预测也会随其重新拟合所依据的验证集一代一并剔除。
    """
    from case_studies.research.population import superseded_members_at

    if cand is None or cand.is_empty():
        return cand
    if "backtest_hash" in cand.columns:
        retired = superseded_members_at(get_case_study_dir(cs), member_kind="backtest")
        if retired:
            cand = cand.filter(~pl.col("backtest_hash").is_in(list(retired)))
    if "prediction_hash" in cand.columns:
        retired_predictions = _retired_prediction_hashes(cs)
        if retired_predictions:
            cand = cand.filter(~pl.col("prediction_hash").is_in(list(retired_predictions)))
    return cand


def _drop_degenerate_predictions(cs: str, cand):
    """筛除预测集选择逻辑拒绝考虑的候选项。

    若 LASSO 或 ElasticNet 在某折将所有系数都压缩为零，该折预测值就恒定，无法排序；汇总 IC 纳入该折后会产生偏差，不能代表模型结果。
    ``degenerate_prediction_sql`` 给出该规则的两种情况——所有预测值并列、导致 IC 为 NULL 的折，以及预测值仅在显示精度上恒定、导致 IC 为非规格化数的折；
    ``selectable_validation_candidates`` 会应用此规则，因此已发布的载体不会属于这些候选项。

    配对是另一条发布路径，但此前未应用此筛选。扫描会回测整个声明群体，而不只回测短名单，因此注册表中确实可能包含退化预测集对应的回测。2026-09-14 在
    us_equities_panel 上测量发现，其预测集中有 15 个退化集，4 条 signal 阶段回测对应其中两个集合；二者 Sharpe 均为 0.6062，而领先项为 0.8977，
    在阶段内排第三和第四。因此仅靠排名无法发现此问题，也没有理由认为随着扫描继续就能发现。

    与 ``_drop_retired_generations`` 相同，此筛选也会用于相同位置：本模块每种排名都按注册表中的 ``sharpe`` 排序。
    """
    if cand is None or cand.is_empty() or "prediction_hash" not in cand.columns:
        return cand
    degenerate = degenerate_prediction_hashes(get_case_study_dir(cs))
    if not degenerate:
        return cand
    return cand.filter(~pl.col("prediction_hash").is_in(list(degenerate)))


def _eligible_candidates(
    cs: str, cand, *, label_restriction: frozenset[str] | None, rung: dict | None
):
    """在一处集中定义本模块排名候选池必须应用的所有筛选条件。

    此处的三种排名——载体遍历、第 1 对和无载体时选取 leader——此前分别重复编写了这套筛选链。这导致所有排名路径都漏掉了选择逻辑已有的退化筛选：只在一处副本
    中加入筛选，不会同步到其他副本，而且每个位置单独看都没有明显错误。

    退役状态和退化状态都决定某行能否发布。基准排除条件描述 challenger 的定义；标签和阶段限制属于案例研究自身的范围。此处**不**包含载体固定条件，因为第 1 对
    有意不应用它。
    """
    cand = _drop_retired_generations(cs, cand)
    cand = _drop_degenerate_predictions(cs, cand)
    if cand is None or cand.is_empty():
        return cand
    if "family" in cand.columns:
        cand = cand.filter(pl.col("family") != "benchmark")
    if label_restriction and "label" in cand.columns:
        cand = cand.filter(pl.col("label").is_in(list(label_restriction)))
    return _apply_rung_restriction(cand, rung)


def populate_paired_metrics(
    cs: str,
    explorer: BacktestExplorer | None = None,
    *,
    label_restriction: frozenset[str] | None = None,
    rung: dict | None = None,
    carrier: CarrierScope,
    periods_per_year: int | None = None,
    verbose: bool = True,
    replace_all: bool,
    write_case_dir: Path | None = None,
    prediction_hashes: PredictionScope,
) -> list[dict]:
    """计算 ``cs`` 的全部六种成对自助法指标，并进行登记。

    此函数提取自 ``20_strategy_synthesis/01_aggregate_synthesis.py`` 中的两个生成循环，并针对单个案例研究执行。Ch20 从模块全局变量读取的各案例选择配置
    现在由参数传入：

    * ``label_restriction``：``strategy_analysis.LABEL_RESTRICTIONS.get(cs)``（例如 sp500_options → ``frozenset({'ret_to_expiry'})``）；多数案例研究为 None。
    * ``rung``：固定阶段案例研究（sp500_options、nasdaq100_microstructure）使用 ``{"predicate", "universe_filter", "exit_at_max_days"}``；
      若固定条件还指定标签，则另外包含 ``label``；其他案例研究为 None。直到 2026-09-14，此条目下方还留有一行
      ``us_firm_characteristics -> config_name == 'default_huber'``，描述的是 2026-08-25 已删除的固定条件；该条件曾选中该案例研究中最弱的高级配置
      （`20_strategy_synthesis/01_aggregate_synthesis.py:365`）。
    * ``periods_per_year``：年化因子。默认读取案例研究自身声明的 ``evaluation.periods_per_year``，而不是依据频率，因此调用方省略此值时会使用本案例的
      年化尺度，而非其他案例的尺度。
    * ``carrier``：``resolve_canonical_rank1_lineage`` 的结果或 ``NO_CARRIER``。提供血缘后，第 2 至第 6 对会使用其验证集和留出集回测，而不在此处重新对注册表
      排名；第 1 对也会固定到其验证集回测。传入载体时，以下代码会拒绝而不是重新排名，因为若第 1 对登记在案例研究不报告的回测下，该载体就会缺少验证集与基准的比较
      证据。直到 2026-09-14，此条目还称第 1 对不受影响；但自拒绝逻辑加入后，这一说法已不成立。``NO_CARRIER`` 保留旧排名逻辑，但它并非规范筛选：它按原始
      Sharpe 排序，既不按共同支持集重新排名，也不应用解析器持有的限制；因此，若调用方能解析血缘，就应传入血缘。固定阶段的案例研究
      （sp500_options、nasdaq100_microstructure）会按解析器不了解的维度进行限制，这也是旧排名逻辑仍然存在的原因。

    ``replace_all`` 会使调用结果成为完整快照：本次没有写入的配对会被删除，因此按不同筛选方式重建时不会遗留上一种筛选方式的行。仅登记会根据
    ``(challenger_hash, benchmark_hash)`` 执行 UPSERT，无法删除不再生成的行，因此值为 False 时只会追加，旧筛选方式的行会与修正后的行并存。若调用没有写入任何行，
    就不会执行清理——这表示重建失败，而非空快照。

    ``periods_per_year`` 过去是 ``freq: str = "daily"``，再通过名称到数量的映射表解析。对于年化因子为 252 的六个案例研究，此默认值恰好正确；其他案例研究则会
    静默地得到错误值：``us_firm_characteristics`` 是月频，因此所有写入的 Sharpe 差值和区间都乘以 sqrt(252)，而非 sqrt(12)，笔记本展示的留出集收尾指标被放大
    4.58 倍。更严重的是，``_min_paired_n(252)`` 返回 21，因此 12 个观测值的留出配对会被跳过，表中缺少对应行，也没有任何记录说明遗漏。

    此处使用整数而不是频率名称，因为名称过去只是再转换为数字，而调用方本来就持有数字。默认读取案例研究声明的年化因子，可避免下一个非 252 年化案例研究仅因省略参数
    就继承错误尺度。

    返回每种配对的汇总字典列表（与 Ch20 生成的 ``paired_rows`` 和 ``extra_paired_rows`` 对应）；每条配对也会通过 ``register_paired_metrics`` 写入
    ``backtest_paired_metrics``。

    ``prediction_hashes`` 将每次候选读取限制在该样本群体中；若需读取整个注册表，则传 ``ENTIRE_REGISTRY``。配对比较的是调用方会报告的两种策略；若从整个注册表选择
    任一侧，已退役一代就可能成为 challenger 或基准，差值也会与发布者已替换的策略进行比较。若发现这些行后重建时不传此参数，就会原样重新写回。

    ``carrier``、``replace_all`` 和 ``prediction_hashes`` 均没有默认值。每个参数都会决定本次写入的数值基于哪些数据计算；此前它们都默认采用最宽范围，因此省略参数
    时，即使类型检查和运行均通过，也会生成看似合理、但恰好在注册表含有调用方不报告的内容时出错的记录——审查、CI 和输出中都看不出来。要求显式传入只会让每个调用点
    多一行代码，也便于检索采用宽范围的调用。见 ``uncertainty.ENTIRE_REGISTRY``。

    ``write_case_dir`` 会将注册表*写入*重定向到另一个案例目录（读取仍来自当前运行树）；验证工具借此将内容写入临时注册表副本，不影响原注册表。
    """
    if explorer is None:
        explorer = BacktestExplorer(cs)
    # 两个范围均由调用方指定，且没有默认值；此处会将哨兵规范化，
    # 使函数主体的其余部分仍与它们过去为
    # `None` 时的读取方式相同。`ENTIRE_REGISTRY` 表示读取整个注册表，`NO_CARRIER` 表示按原始 Sharpe
    # 重新排名。为何二者都不能作为默认值，见 `uncertainty.ENTIRE_REGISTRY`。
    live = None if isinstance(prediction_hashes, EntireRegistry) else list(prediction_hashes)
    lineage = None if isinstance(carrier, NoCarrier) else carrier
    if periods_per_year is None:
        from case_studies.utils.uncertainty import periods_per_year_from_setup

        periods_per_year = int(periods_per_year_from_setup(cs))
    ppy = int(periods_per_year)
    rows: list[dict] = []
    written_keys: set[tuple[str, str]] = set()

    def _pair(cs_, challenger_hash, benchmark_hash, *args, **kwargs):
        result = _populate_pair(cs_, challenger_hash, benchmark_hash, *args, **kwargs)
        if "skip" not in result:
            written_keys.add((challenger_hash, benchmark_hash))
        return result

    # -- 配对 #1：signal rank-1（整体） ↔ equal-weight（整体） -----------
    cand = pl.concat(
        [_best_for_rung(explorer, s, rung, prediction_hashes=live) for s in _PAIRED_STAGES],
        how="diagonal_relaxed",
    )
    skip_pair1 = False
    if cand.is_empty() or "backtest_hash" not in cand.columns:
        skip_pair1 = True
    if not skip_pair1:
        # 注意：第 1 对（Ch20 循环 A）仅应用阶段限制，不应用
        # 载体固定；第 2 至第 6 对（循环 B）则两种限制都应用。保留
        # 这一差异，才能与固定载体的案例研究（us_firm_characteristics）保持一致。
        cand = _eligible_candidates(cs, cand, label_restriction=label_restriction, rung=rung)
        if cand.is_empty():
            skip_pair1 = True
    if not skip_pair1:
        # 本排名按 raw Sharpe 排序，而规范解析器并非如此：有 conformal 候选项时，它会
        # 按精确的共同 timestamp 支持集重新排名，
        # 因此可能返回 raw Sharpe 较低的行。两者也可能精确打平——
        # 未生效的风险覆盖会使收益与其下方的 allocation 阶段完全相同，
        # 精确到最后一位；去重后便保留排序先输出的任一行。
        #
        # 无论哪种情况，配对最终都会登记在案例研究不报告的回测下；
        # 笔记本查找该载体验证集到基准的证据时，
        # 就会发现没有记录。因此若提供 carrier，应使用它而不重新排名：
        # 调用方已通过规范筛选解析出它，这是本排名所近似的正确答案。
        # 若没有 carrier，则保留当前排序，并以 `backtest_hash` 作为最终排序键，
        # 确保选择至少是确定的。
        carrier_backtest = str(lineage["val_backtest_hash"]) if lineage else None
        cand1 = cand.sort(["sharpe", "backtest_hash"], descending=[True, False]).unique(
            subset=["prediction_hash"], keep="first", maintain_order=True
        )
        if carrier_backtest is not None:
            pinned = cand.filter(pl.col("backtest_hash") == carrier_backtest)
            if pinned.is_empty():
                raise RuntimeError(
                    f"the carrier {carrier_backtest} passed for {cs} is not among the "
                    f"{cand.height} candidates this ranking sees. Pair #1 would be registered "
                    "under a different backtest than the one the case study reports."
                )
            cand1 = pinned
        leader_hash = cand1["backtest_hash"][0]
        leader_label = cand1["label"][0] if "label" in cand1.columns else None
        if leader_label:
            bench_resolution = _benchmark_returns_from_artifact(cs, leader_label)
            chal = _aligned_returns(cs, leader_hash)
            if bench_resolution and chal is not None:
                benchmark_hash, base, resolved_bench_label = bench_resolution
                min_n = _min_paired_n(ppy)
                aligned = chal.join(base, on="timestamp", how="inner", suffix="_b")
                if aligned.height >= min_n:
                    c_arr = aligned["ret"].to_numpy()
                    b_arr = aligned["ret_b"].to_numpy()
                    # 在此处确定样本长度，并在 `compute_paired_uncertainty` 中修剪一次；
                    # 为何传入时不预先修剪配对，见 `_populate_pair`。
                    if joint_returns(c_arr, b_arr)[0].size >= min_n:
                        paired = compute_paired_uncertainty(
                            c_arr,
                            b_arr,
                            periods_per_year=ppy,
                            case_study=cs,
                            label=leader_label,
                            n_boot=2000,
                            seed=42,
                        )
                        if paired:
                            benchmark_kind = (
                                f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}"
                                "_side_artifact"
                            )
                            register_paired_metrics(
                                cs,
                                leader_hash,
                                benchmark_hash,
                                paired,
                                benchmark_kind=benchmark_kind,
                                periods_per_year=ppy,
                                case_dir=write_case_dir,
                            )
                            written_keys.add((leader_hash, benchmark_hash))
                            rows.append(
                                {
                                    "case_study": DISPLAY_NAMES.get(cs, cs),
                                    "kind": benchmark_kind,
                                    "label": leader_label,
                                    "benchmark_label": resolved_bench_label,
                                    "sharpe_diff": paired.get("sharpe_diff"),
                                    "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
                                    "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
                                    "info_ratio": paired.get("info_ratio"),
                                    "p_value": paired.get("p_value"),
                                    "prob_wins": paired.get("prob_challenger_wins"),
                                }
                            )

    # -- 配对 #2-6：留出集与阶段转换 -----------------------------
    cand = pl.concat(
        [_best_for_rung(explorer, s, rung, prediction_hashes=live) for s in _PAIRED_STAGES],
        how="diagonal_relaxed",
    )
    if cand.is_empty() or "backtest_hash" not in cand.columns:
        _report(cs, rows, verbose)
        return rows
    # 第 1 对会筛除已退役成员，此候选池也必须如此：若未传入 carrier，leader 会从下方排名中
    # 选出，而已被替代的行仍会参与排名。
    cand = _eligible_candidates(cs, cand, label_restriction=label_restriction, rung=rung)
    if cand.is_empty():
        _report(cs, rows, verbose)
        return rows
    cand = cand.sort("sharpe", descending=True).unique(
        subset=["prediction_hash"], keep="first", maintain_order=True
    )

    if lineage is None:
        leader = cand.row(0, named=True)
    else:
        # 调用方通过 ``resolve_canonical_rank1_lineage`` 解析了 carrier，
        # 因此应使用该载体，而不重新排名。二者在实践中确实会不同，不只在原理上不同：
        # 上方排名按 raw Sharpe 排序，规范解析器则会
        # 按精确的共同 timestamp 支持集重新排列 conformal 候选项。在
        # us_firm_characteristics 中，这会区分已退役的
        # ``walk_forward_v2`` 运行和取代它的 ``walk_forward_v3`` 运行；配对曾登记在
        # 案例研究不再报告的载体下。
        leader = {
            "backtest_hash": lineage["val_backtest_hash"],
            "prediction_hash": lineage["val_prediction_hash"],
            "label": lineage["label"],
            "family": lineage["family"],
            "config_name": lineage["config_name"],
        }
    leader_hash = leader["backtest_hash"]
    leader_phash = leader["prediction_hash"]
    leader_label = leader.get("label")
    if not leader_label:
        _report(cs, rows, verbose)
        return rows

    chal_full = _aligned_returns(cs, leader_hash)
    if chal_full is None:
        _report(cs, rows, verbose)
        return rows

    # 配对 #2：跨阶段 rank-1 留出集 ↔ equal-weight（留出窗口）
    val_rank1 = _val_rank1_carrier(
        cs,
        explorer,
        label_restriction=label_restriction,
        rung=rung,
        prediction_hashes=live,
        retired_hashes=_retired_prediction_hashes(cs),
    )
    val_spec = val_rank1["spec"] if val_rank1 else None
    # 载体的训练哈希和检查点都会在
    # ``_holdout_lineage_for`` 中根据这一个预测哈希解析，因此同一血缘的
    # 优先条件不会被调用方只应用一半。
    #
    # 这是遍历所得的载体，不是 `leader_phash`。若 leader 自身没有留出结果，遍历会跳过它，
    # 因此二者会指向不同候选项；若将 leader 的哈希与后续候选的 spec 一起传入，
    # 就会请求一个与二者都不匹配的留出结果。过去固定筛选放宽到未固定查询掩盖了该问题；
    # 如今固定条件严格执行后，则会返回 None。
    if lineage is None:
        ho_lineage = _holdout_lineage_for(
            cs,
            leader_label,
            strategy_spec=val_spec,
            label_restriction=label_restriction,
            rung=rung,
            prefer_prediction_hash=val_rank1["prediction_hash"] if val_rank1 else leader_phash,
            retired_hashes=_retired_prediction_hashes(cs),
        )
    elif lineage.get("holdout_backtest_hash") is None:
        ho_lineage = None
    else:
        # 与 leader 相同的规则：调用方指定的血缘就是答案。
        # 其留出集结果是对此确切配置的重新拟合，因此第 3 对比较的是
        # 同一策略在两个时段的表现，而非两个模型。
        ho_lineage = {
            "backtest_hash": lineage["holdout_backtest_hash"],
            "label": lineage["label"],
            "family": lineage["family"],
            "config_name": lineage["config_name"],
        }
    ho_hash = ho_lineage["backtest_hash"] if ho_lineage else None
    ho_label = ho_lineage["label"] if ho_lineage else leader_label
    chal_ho = _aligned_returns(cs, ho_hash) if ho_hash else None
    bench_ho_resolved = _benchmark_returns_from_artifact(cs, ho_label, period="holdout")

    baseline_kind = SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, "equal_weight")
    if bench_ho_resolved is not None and chal_ho is not None:
        bench_ho_hash, bench_ho_norm, bench_ho_label = bench_ho_resolved
        rows.append(
            _pair(
                cs,
                ho_hash,
                bench_ho_hash,
                f"{baseline_kind}_holdout_side_artifact",
                chal_ho,
                bench_ho_norm,
                ppy,
                ho_label,
                benchmark_label=bench_ho_label,
                write_case_dir=write_case_dir,
            )
        )
    else:
        skip_parts: list[str] = []
        if chal_ho is None:
            skip_parts.append("no_holdout_challenger_returns")
        if bench_ho_resolved is None:
            skip_parts.append("no_holdout_benchmark_artifact")
        rows.append(
            {
                "cs": cs,
                "kind": f"{baseline_kind}_holdout_side_artifact",
                "label": ho_label,
                "benchmark_label": None,
                "skip": "+".join(skip_parts),
            }
        )

    # 配对 #3：留出集 rank-1 ↔ 同一血缘的验证集回测
    if chal_ho is not None and ho_lineage is not None:
        ho_family = ho_lineage["family"]
        ho_config = ho_lineage["config_name"]
        same_lineage = (
            ho_family == leader["family"]
            and ho_config == leader["config_name"]
            and ho_label == leader_label
        )
        if same_lineage:
            val_self_hash = leader_hash
            val_self_returns = chal_full
        else:
            val_self_hash = _val_backtest_for_lineage(
                cs, ho_family, ho_config, ho_label, prediction_hashes=live
            )
            val_self_returns = _aligned_returns(cs, val_self_hash) if val_self_hash else None
        if val_self_hash is not None and val_self_returns is not None:
            rows.append(
                _pair(
                    cs,
                    ho_hash,
                    val_self_hash,
                    "val_rank1_self",
                    chal_ho,
                    val_self_returns,
                    ppy,
                    ho_label,
                    disjoint_windows=True,
                    write_case_dir=write_case_dir,
                )
            )

    # 配对 #4-6：验证集 rank-1 血缘上的阶段转换。
    #
    # 这些配对保留默认修剪规则，而不使用风险覆盖规则；
    # 因为此处并未确定风险覆盖规则所需的任一条件。
    #
    # `champion_lineage` 会独立选择每个阶段中 Sharpe 最高的回测，只共享预测哈希；因此
    # allocation 记录不一定是 cost 记录的上游，
    # risk 记录也不一定建立在 cost 记录上。
    # 该配对比较的是阶段，而非已证实的父子关系。
    #
    # 这些阶段的 challenger 也可能包含真实的预热期。`conformal_weighted` 只保留已有
    # 先验校准的时间戳（backtest_runner.py:2240），
    # 因此前面的交易时段缺失，是因为当时还不能行动，
    # 而不是它选择不行动。修剪这些数据是正确的；风险覆盖规则会保留它们。
    #
    # `17_risk_management` 和 `18_strategy_analysis` 会使用风险覆盖规则，
    # 因为其中的覆盖策略按构造与自己的无覆盖载体配对，
    # 而不是通过按 Sharpe 最高的查询选择。此处保留默认规则，
    # 也使本生成器与 `20_strategy_synthesis/01_aggregate_synthesis.py` 保持一致。
    # 后者会用自己的强制转换副本，
    # 将相同的阶段转换写入同一张表；`tests/test_uncertainty_cscv.py` 会对两者进行交叉校验。
    lineage = explorer.champion_lineage(leader_phash)
    # 配对由 `STAGE_SEQUENCE` 中连续的*已出现*阶段构成，而非固定列表。
    # 未运行 risk 阶段的案例研究仍会得到 allocation 到 cost 的比较，
    # 而不会因中间阶段缺失而同时丢失两种转换。
    present = [s for s in STAGE_SEQUENCE if lineage.get(s)]
    for prev_stage, this_stage in zip(present, present[1:]):
        kind = f"{prev_stage}_leader"
        prev_entry = lineage[prev_stage]
        this_entry = lineage[this_stage]
        # 只将某阶段与实际建立在其上的阶段配对。
        # `champion_lineage` 会独立选择各阶段的最佳回测；若某案例研究的 cost 扫描
        # 克隆的是 allocation 载体，而非选中的 risk overlay，
        # risk 和 cost 记录便是同级项；若对它们配对，
        # 就会把两种无关策略的全部差值都错记为交易成本。
        if not descends_from(
            this_entry.get("_strategy", {}), prev_entry.get("_strategy", {}), prev_stage
        ):
            if verbose:
                print(
                    f"  skip {prev_stage} -> {this_stage}: the {this_stage} leader is not "
                    f"built on the {prev_stage} leader"
                )
            continue
        prev_hash = prev_entry["backtest_hash"]
        this_hash = this_entry["backtest_hash"]
        prev_returns = _aligned_returns(cs, prev_hash)
        this_returns = _aligned_returns(cs, this_hash)
        if prev_returns is None or this_returns is None:
            continue
        rows.append(
            _pair(
                cs,
                this_hash,
                prev_hash,
                kind,
                this_returns,
                prev_returns,
                ppy,
                leader_label,
                write_case_dir=write_case_dir,
            )
        )

    # 只有在所有配对均已运行的路径上才执行清理。
    # 上方的提前返回会留下不完整集合；若据此清理，就会删除先前完整运行生成的配对。
    # 陈旧的表仍可恢复；已删除的行则无法恢复。
    if replace_all:
        _prune_paired_metrics(cs, written_keys, write_case_dir, verbose)
    _report(cs, rows, verbose)
    return rows


def _prune_paired_metrics(
    cs: str,
    written_keys: set[tuple[str, str]],
    write_case_dir: Path | None,
    verbose: bool,
) -> int:
    """删除本次运行没有写入的 ``backtest_paired_metrics`` 记录，并返回删除数量。

    删除的是补集而非整张表：重建会写入当前筛选方式生成的配对，未写入的行都来自先前的筛选方式。当 ``written_keys`` 为空时有意不删除任何记录——没有生成配对表示
    运行失败，而将结果保存为空快照会摧毁上一次成功生成的内容。
    """
    if not written_keys:
        if verbose:
            print(
                f"[paired_metrics] {cs}: no pairs written, keeping existing rows",
                flush=True,
            )
        return 0
    case_dir = write_case_dir if write_case_dir is not None else get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.is_file():
        return 0
    db = sqlite3.connect(str(db_path), timeout=120.0)
    try:
        db.execute("PRAGMA busy_timeout = 60000;")
        existing = {
            (row[0], row[1])
            for row in db.execute(
                "SELECT challenger_hash, benchmark_hash FROM backtest_paired_metrics"
            )
        }
        obsolete = existing - written_keys
        if obsolete:
            db.executemany(
                "DELETE FROM backtest_paired_metrics "
                "WHERE challenger_hash = ? AND benchmark_hash = ?",
                sorted(obsolete),
            )
        db.commit()
    finally:
        db.close()
    if obsolete and verbose:
        print(f"[paired_metrics] {cs}: pruned {len(obsolete)} obsolete pair(s)", flush=True)
    return len(obsolete)


def _report(cs: str, rows: list[dict], verbose: bool) -> None:
    if not verbose:
        return
    written = [r for r in rows if "skip" not in r]
    skipped = [r for r in rows if "skip" in r]
    print(
        f"[paired_metrics] {cs}: {len(written)} pairs written, {len(skipped)} skipped", flush=True
    )
    for r in written:
        print(f"    + {r.get('kind')}: sharpe_diff={r.get('sharpe_diff')}", flush=True)
    for r in skipped:
        print(f"    - {r.get('kind')}: {r.get('skip')}", flush=True)
