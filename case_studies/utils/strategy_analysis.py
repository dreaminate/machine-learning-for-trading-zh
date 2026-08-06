"""策略分析绘图辅助函数与评估文件写入器。

作为 ``BacktestExplorer`` 的配套模块，为各案例的 ``strategy_analysis.py``
notebook 生成图形和结构化工件。

用法::

    from case_studies.utils.strategy_analysis import (
        plot_ic_vs_sharpe,
        plot_sharpe_waterfall,
        plot_concentration_curve,
        plot_cost_decay,
        plot_equity_drawdown,
        load_holdout_metrics,
        write_strategy_assessment,
        load_strategy_assessment,
    )
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from case_studies.utils.notebook_contracts import degenerate_prediction_sql

# ---------------------------------------------------------------------------
# 规范 rank-1 解析（遵循 LABEL_RESTRICTIONS）
# ---------------------------------------------------------------------------
#
# 按案例设置可作为已登记策略锚点的标签白名单。当前只有 sp500_options，且仅允许
# ret_to_expiry。四个旧版诊断变体 fwd_ret_5d、fwd_ret_10d、fwd_ret_dh_5d、
# fwd_ret_dh_10d 已于 2026-05-17 从 sweep 与 registry 中移除。它们走向量化回测
# 路径，该路径把 5 日/10 日远期收益当作日收益，导致 Sharpe 被放大到不可信水平，
# 例如 fwd_ret_10d allocation Sharpe 约为 6.5。ret_to_expiry 走 HTM 日频 MTM
# cohort 路径，是该案例唯一具有诚实成本模型的标签。该定义与
# 20_strategy_synthesis/holdout.py::LABEL_RESTRICTIONS 对应，必须保持同步
LABEL_RESTRICTIONS: dict[str, frozenset[str]] = {
    "sp500_options": frozenset({"ret_to_expiry"}),
}


# 按案例固定规范投资标的池：case_study -> 可作为已登记 rank-1 锚点的
# strategy.signal.universe_filter 值。sp500_options 只交易 liquid 子集，即
# half-spread 最低的五分位。完整标的池的期权往返价差会耗尽方差风险溢价，因此
# 完整标的池行不能参与 rank-1 选择；完整标的池只保留用于第 18 章
# htm_cost_cascade 比较，不能作为部署 carrier。若没有该约束，标准 sweep 登记的
# 完整标的池 allocation 回测，例如 2026-05-31 的 L1-grid rollout，会按原始 Sharpe
# 混入 rank-1，并使 liquid lineage 的 holdout 失去锚点。该定义与
# 20_strategy_synthesis/holdout.py 中的 select_best_models 对应，必须保持同步
UNIVERSE_RESTRICTIONS: dict[str, str] = {
    "sp500_options": "liquid",
}


# 按案例固定 carrier：case_study -> validation backtest_hash 前缀。当跨阶段 validation
# rank-1 与分散度更高或估计更精确的配置在统计上并列时，部署后者作为规范 carrier。
# 这是预先记录的 validation 阶段 tie-break，不是基于 holdout 的选择
#
# us_firm_characteristics：validation Sharpe 约 2.75，以下两项基本并列
#   A = leaves_7_mae / score_weighted（跨阶段 rank-1，2.7589）；
#   B = default_huber / equal_weight（signal 阶段 rank-1，2.7542）。
# backtest_metrics 中 block-bootstrap Sharpe CI：B 为 [2.33, 3.37]，宽度 1.04；
# A 为 [2.10, 3.57]，宽度 1.46。B 的估计精度约高 29%，波动率更低，且持有 50 个
# 等权证券，而 A 为 10 个 score-weighted 证券。B 的分散度也高得多，holdout MaxDD
# 为 -8.6%，A 为 -34%。两项判断都基于 validation，因此固定 B 为部署 carrier。
# 固定行是 allocation 阶段的 default_huber/equal_weight t50。若重建 sweep，
# 可重新查询 validation allocation rank-1，并限制 config_name='default_huber'
# 且 allocation.method='equal_weight'。该字典会被
# 20_strategy_synthesis/01_aggregate_synthesis.py 导入，用于固定第 20.5 节和
# 图 20.7 的 allocator 比较 spine，二者必须保持同步
CARRIER_PINS: dict[str, str] = {
    "us_firm_characteristics": "e676e1989e1f",
}


def select_holdout_self_backtest(
    case_study: str,
    val_backtest_hash: str,
) -> str | None:
    """返回策略 spec 与指定 validation rank-1 回测完全一致的 holdout backtest_hash。

    这是第 6 节 holdout 闭环中规范 ``val_rank1_self`` lineage 的锚点：在 holdout
    预测集上重放 validation rank-1 策略得到的 holdout 回测。按策略 spec 匹配，
    而不是在共享 ``training_hash`` 的候选中选择最大 Sharpe，可避免实验性旁路
    allocator 干扰查询，尤其是 ``conformal_weighted``。这些 allocator 可能共享
    holdout 预测集，但方法不同于 validation rank-1。若没有该约束，某个 allocator
    变体的 holdout Sharpe 恰好更高时，会静默替换第 6 节锚点，导致读取方找不到
    写在规范 lineage holdout hash 上的 ``backtest_paired_metrics``
    ``val_rank1_self`` 配对。

    没有匹配的 holdout 回测时返回 ``None``。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    with sqlite3.connect(str(db_path)) as db:
        row = db.execute(
            "SELECT prediction_hash, spec_json FROM backtest_runs WHERE backtest_hash = ?",
            (val_backtest_hash,),
        ).fetchone()
        if row is None:
            return None
        val_pred_hash, val_spec_json = row
        val_strategy = json.loads(val_spec_json).get("strategy", {})

        train_row = db.execute(
            "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?",
            (val_pred_hash,),
        ).fetchone()
        if train_row is None:
            return None
        training_hash = train_row[0]

        candidates = db.execute(
            """
            SELECT b.backtest_hash, b.spec_json
            FROM backtest_runs b
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            WHERE p.training_hash = ? AND p.split = 'holdout'
            ORDER BY bm.sharpe DESC NULLS LAST
            """,
            (training_hash,),
        ).fetchall()

    for bh, spec_json in candidates:
        candidate_strategy = json.loads(spec_json).get("strategy", {})
        if candidate_strategy == val_strategy:
            return bh
    return None


def resolve_canonical_rank1_lineage(case_study: str) -> dict[str, Any]:
    """解析案例的规范 validation rank-1 及其匹配 holdout。

    跨阶段 validation rank-1 定义为 split='validation' 且 stage 属于 signal、
    allocation、risk_overlay 的最大 Sharpe；有 LABEL_RESTRICTIONS 的案例同时应用
    该限制。holdout 按 rank-1 预测集的 training_hash 匹配。所有 strategy_analysis
    notebook 都应使用本函数，不要硬编码 hash。每次重建 sweep 后，硬编码 hash 都会
    过期；遗漏 LABEL_RESTRICTIONS 的查询则会把诊断变体行，例如 sp500_options
    fwd_ret_10d Sharpe 约 9.7，错误地列为 rank-1 候选。

    返回字典包含 ``val_backtest_hash``、``val_prediction_hash``、
    ``val_stage``, ``val_sharpe``, ``training_hash``, ``family``,
    ``config_name``, ``label``, ``holdout_backtest_hash``,
    ``holdout_prediction_hash``、``holdout_sharpe``。尚无匹配 holdout 行时，
    holdout 字段为 None。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    label_filter = LABEL_RESTRICTIONS.get(case_study)
    universe_pin = UNIVERSE_RESTRICTIONS.get(case_study)
    carrier_pin = CARRIER_PINS.get(case_study)

    base_select = """
        SELECT b.backtest_hash, b.prediction_hash, b.stage,
               t.training_hash, t.family, t.config_name, t.label,
               bm.sharpe
        FROM backtest_runs b
        JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
        JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
        JOIN training_runs t ON t.training_hash = p.training_hash
    """

    if carrier_pin:
        # 已记录的先验 carrier 固定规则：直接解析固定的 validation 回测，不使用跨阶段
        # 最大 Sharpe rank-1。原因参见 CARRIER_PINS，即在 validation 阶段按 CI 宽度
        # 与分散度打破统计并列
        val_sql = base_select + (
            " WHERE b.backtest_hash LIKE ?"
            " AND p.split = 'validation'"
            " AND bm.sharpe IS NOT NULL"
            + degenerate_prediction_sql("p.prediction_hash")
            + " ORDER BY bm.sharpe DESC LIMIT 1"
        )
        params: tuple = (carrier_pin + "%",)
    else:
        val_sql = base_select + (
            " WHERE b.stage IN ('signal','allocation','risk_overlay','holdout')"
            " AND p.split = 'validation'"
            " AND bm.sharpe IS NOT NULL"
            " AND t.family != 'benchmark'" + degenerate_prediction_sql("p.prediction_hash")
        )
        params = ()
        if label_filter:
            placeholders = ",".join("?" for _ in label_filter)
            val_sql += f" AND t.label IN ({placeholders})"
            params = tuple(label_filter)
        if universe_pin:
            val_sql += " AND json_extract(b.spec_json, '$.strategy.signal.universe_filter') = ?"
            params = params + (universe_pin,)
        # Tie-break：Sharpe 相同的行中，优先只含 signal、没有 allocation 配置块的 spec。
        # 例如 signal 阶段等权选择及其经济上完全相同、共享预测的 equal_weight
        # allocation 阶段重跑。holdout 会重放只含 signal 的 spec，因此该选择使规范
        # lineage 始终能与 holdout 配对。最后使用 ``backtest_hash`` 保证排序确定性
        val_sql += (
            " ORDER BY bm.sharpe DESC,"
            " (json_extract(b.spec_json, '$.strategy.allocation') IS NULL) DESC,"
            " b.backtest_hash ASC LIMIT 1"
        )

    db = sqlite3.connect(str(db_path))
    try:
        val = db.execute(val_sql, params).fetchone()
        if val is None:
            raise RuntimeError(
                f"No validation rank-1 candidate for {case_study} (label_filter={label_filter})"
            )
        (val_bh, val_ph, val_stage, train_h, family, config_name, label, val_sharpe) = val

    finally:
        db.close()

    # 按策略 spec 将 holdout 匹配到 validation rank-1 回测，防止同一 holdout 预测集上的
    # 实验性旁路 allocator，例如 conformal_weighted，替换规范 lineage
    ho_bh = select_holdout_self_backtest(case_study, val_bh)
    ho_ph: str | None = None
    ho_sharpe: float | None = None
    if ho_bh is not None:
        db = sqlite3.connect(str(db_path))
        try:
            ho_row = db.execute(
                """
                SELECT b.prediction_hash, bm.sharpe
                FROM backtest_runs b
                LEFT JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
                WHERE b.backtest_hash = ?
                """,
                (ho_bh,),
            ).fetchone()
        finally:
            db.close()
        if ho_row is not None:
            ho_ph, ho_sharpe = ho_row

    return {
        "val_backtest_hash": val_bh,
        "val_prediction_hash": val_ph,
        "val_stage": val_stage,
        "val_sharpe": val_sharpe,
        "training_hash": train_h,
        "family": family,
        "config_name": config_name,
        "label": label,
        "holdout_backtest_hash": ho_bh,
        "holdout_prediction_hash": ho_ph,
        "holdout_sharpe": ho_sharpe,
    }


# ---------------------------------------------------------------------------
# Spine CI / kill-gate 辅助函数（三状态约定）
# ---------------------------------------------------------------------------

CIStatus = Literal["excludes_zero_strong", "straddles_zero", "no_data"]
GateStatus = Literal["pass", "fail", "no_data"]


def ci_status(lo: float | None, hi: float | None) -> CIStatus:
    """Spine 第 3、6、7 节统一使用的三档 CI 连续状态。

    `no_data` 只表示 CI 边界缺失，例如上游未执行 bootstrap 或 registry 中为 NULL；
    它*不是*低可信度分类。
    """
    if lo is None or hi is None:
        return "no_data"
    if lo > 0 or hi < 0:
        return "excludes_zero_strong"
    return "straddles_zero"


def gate1_validation_sharpe_geq_zero(sharpe_ci_lo: float | None) -> GateStatus:
    """Kill gate 1：validation 全期间 Sharpe CI 下界 >= 0。

    CI 下界缺失时返回 ``no_data``。
    """
    if sharpe_ci_lo is None:
        return "no_data"
    return "pass" if sharpe_ci_lo >= 0 else "fail"


def gate2_holdout_diff_not_excludes_zero_negatively(
    diff_ci_status: CIStatus, sharpe_diff: float | None
) -> GateStatus:
    """Kill gate 2：holdout 策略相对 EW 的 Sharpe 差值 CI 不在负方向排除零。

    通过：差值 CI 未明显排除零，或在正方向明显排除零。失败：差值 CI 明显排除零，
    且点估计为负。差值 CI 状态为 ``no_data`` 或缺少 ``sharpe_diff`` 时返回
    ``no_data``。
    """
    if diff_ci_status == "no_data" or sharpe_diff is None:
        return "no_data"
    if diff_ci_status == "excludes_zero_strong" and sharpe_diff < 0:
        return "fail"
    return "pass"


def fmt_gate(status: GateStatus) -> str:
    """返回 kill-gate 打印汇总中使用的状态标签。"""
    return {"pass": "PASS", "fail": "FAIL", "no_data": "NO DATA"}[status]


def gate_passes(status: GateStatus) -> bool | None:
    """返回可 JSON 序列化的状态：通过为 True，失败为 False，无数据为 None。

    替代 ``strategy_assessment.json`` 中的 ``bool(gate_pass)``，避免 CI 缺失时
    被静默转换为 True。
    """
    return {"pass": True, "fail": False, "no_data": None}[status]


# ---------------------------------------------------------------------------
# Holdout 指标加载器
# ---------------------------------------------------------------------------


def load_holdout_metrics(case_study: str) -> dict[str, Any]:
    """从 registry 加载 holdout 预测与回测指标。

    返回字典包含 available、holdout_sharpe、holdout_ic、holdout_cagr、
    holdout_maxdd、family、config_name、label。没有 holdout 数据时，
    所有值均为 None。
    """
    import sqlite3

    from utils.paths import get_case_study_dir

    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    result: dict[str, Any] = {
        "available": False,
        "holdout_sharpe": None,
        "holdout_ic": None,
        "holdout_cagr": None,
        "holdout_maxdd": None,
        "family": None,
        "config_name": None,
        "label": None,
    }
    if not db_path.exists():
        return result

    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT tr.family, tr.config_name, tr.label,
                   pm.ic_mean,
                   bm.sharpe, bm.cagr, bm.max_drawdown
            FROM prediction_sets ps
            JOIN training_runs tr ON ps.training_hash = tr.training_hash
            LEFT JOIN prediction_metrics pm
                ON ps.prediction_hash = pm.prediction_hash
            LEFT JOIN backtest_runs br
                ON ps.prediction_hash = br.prediction_hash AND br.stage = 'signal'
            LEFT JOIN backtest_metrics bm
                ON br.backtest_hash = bm.backtest_hash
            WHERE ps.split = 'holdout'
            ORDER BY bm.sharpe DESC NULLS LAST, pm.ic_mean DESC NULLS LAST
            LIMIT 1
            """,
        ).fetchone()
        if row:
            holdout_sharpe, holdout_cagr, holdout_maxdd = row[4], row[5], row[6]
            available = (
                holdout_sharpe is not None
                and holdout_cagr is not None
                and holdout_maxdd is not None
            )
            result.update(
                available=available,
                family=row[0],
                config_name=row[1],
                label=row[2],
                holdout_ic=row[3],
                holdout_sharpe=holdout_sharpe,
                holdout_cagr=holdout_cagr,
                holdout_maxdd=holdout_maxdd,
            )
    finally:
        db.close()
    return result


# ---------------------------------------------------------------------------
# 图 1：IC 与 signal 阶段 Sharpe
# ---------------------------------------------------------------------------


def plot_ic_vs_sharpe(
    explorer,
    *,
    highlight_sources: list[str] | None = None,
    ew_sharpe: float | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """绘制 IC 与 signal 阶段 Sharpe 的散点图并添加标注。

    参数
    ----
    explorer : BacktestExplorer
    highlight_sources : list[str], optional
        需要突出显示的模型 source，例如 model_analysis 推荐项。
    ew_sharpe : float, optional
        等权 benchmark Sharpe，以水平线绘制。
    ax : plt.Axes, optional

    返回
    ----
    plt.Figure
    """
    # 加载全部 signal 阶段回测
    all_bt = explorer.best(stage="signal", top_n=9999)
    if all_bt.is_empty():
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No signal backtests", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))
    else:
        fig = ax.figure

    ic = all_bt["ic_mean"].to_numpy()
    sharpe = all_bt["sharpe"].to_numpy()
    sources = all_bt["source"].to_list()
    families = all_bt["family"].to_list()

    # 基础散点：全部点使用浅灰色
    ax.scatter(ic, sharpe, c="lightgray", s=20, alpha=0.5, zorder=1, label="_all")

    # 突出显示推荐模型
    if highlight_sources:
        mask = np.array([s in highlight_sources for s in sources])
        if mask.any():
            # 按模型族着色
            family_colors = _family_color_map()
            highlighted_families = [families[i] for i in range(len(families)) if mask[i]]
            colors = [family_colors.get(f, "#333333") for f in highlighted_families]
            ax.scatter(
                ic[mask],
                sharpe[mask],
                c=colors,
                s=60,
                alpha=0.8,
                edgecolors="black",
                linewidths=0.5,
                zorder=3,
            )
            # 添加模型族图例
            seen = set()
            for f in highlighted_families:
                if f not in seen:
                    ax.scatter([], [], c=family_colors.get(f, "#333333"), s=60, label=f)
                    seen.add(f)

    # 标注前三项
    top_idx = np.argsort(sharpe)[-3:]
    for idx in top_idx:
        label = sources[idx].split("/")[-1]
        ax.annotate(
            label,
            (ic[idx], sharpe[idx]),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=8,
            alpha=0.8,
        )

    # EW benchmark 线
    if ew_sharpe is not None:
        ax.axhline(
            ew_sharpe,
            color="red",
            linestyle="--",
            alpha=0.5,
            label=f"EW baseline ({ew_sharpe:.2f})",
        )

    ax.set_xlabel("Information Coefficient (IC)")
    ax.set_ylabel("Signal-Stage Sharpe")
    ax.set_title("Signal Quality vs Strategy Performance")
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    return fig


# ---------------------------------------------------------------------------
# 图 2：Sharpe 演进瀑布图（锁定 lineage）
# ---------------------------------------------------------------------------


def plot_sharpe_waterfall(
    lineage: dict[str, dict],
    *,
    ax: plt.Axes | None = None,
    ci_lo: dict[str, float] | None = None,
    ci_hi: dict[str, float] | None = None,
) -> plt.Figure:
    """锁定 lineage 的瀑布图：signal -> allocation -> cost -> risk。

    参数
    ----
    lineage : dict
        来自 ``BacktestExplorer.champion_lineage()``。
    ax : plt.Axes, optional
    ci_lo, ci_hi : dict, optional
        以阶段名为键的 block-bootstrap 95% CI 边界。提供时，在各阶段柱上绘制
        非对称误差线。

    返回
    ----
    plt.Figure
    """
    stage_order = ["signal", "allocation", "cost_sensitivity", "risk_overlay"]
    stage_labels = {
        "signal": "Signal",
        "allocation": "Allocation",
        "cost_sensitivity": "Costs",
        "risk_overlay": "Risk Overlay",
    }

    stages: list[str] = []
    stage_keys: list[str] = []
    sharpes: list[float] = []
    annotations: list[str] = []

    for s in stage_order:
        if s not in lineage:
            continue
        info = lineage[s]
        stages.append(stage_labels[s])
        stage_keys.append(s)
        sharpes.append(info["sharpe"])

        if s == "signal":
            method = info.get("signal_method", "")
            top_k = info.get("top_k", "")
            annotations.append(f"{method}\nk={top_k}" if top_k else method)
        elif s == "allocation":
            annotations.append(info.get("allocator", ""))
        elif s == "cost_sensitivity":
            cost = info.get("cost_bps", "?")
            annotations.append(f"{cost} bps")
        elif s == "risk_overlay":
            annotations.append(info.get("risk_name", ""))

    if not stages:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No lineage data", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    x = np.arange(len(stages))
    colors: list[str] = []
    for i in range(len(sharpes)):
        if i == 0:
            colors.append("#2196F3")
        elif sharpes[i] >= sharpes[i - 1]:
            colors.append("#4CAF50")
        else:
            colors.append("#F44336")

    bars = ax.bar(x, sharpes, color=colors, width=0.6, edgecolor="white", linewidth=0.5)

    # 记录实际覆盖点估计的 CI，使下方数值标签锚定在柱或误差线的上边缘，而不是
    # 锚定在低于柱顶的过期 ``ci_hi``
    ci_brackets_point: set[int] = set()
    skipped_ci_stages: list[str] = []
    if ci_lo is not None and ci_hi is not None:
        err_lo = []
        err_hi = []
        valid_idx = []
        valid_centers = []
        for i, k in enumerate(stage_keys):
            lo = ci_lo.get(k)
            hi = ci_hi.get(k)
            if lo is None or hi is None:
                continue
            # 早期 engine 运行留下的过期 CI 可能不覆盖当前点估计。此时跳过，不让
            # matplotlib 抛错，同时记录过期状态，使 notebook 输出明确暴露数据质量
            # 问题，而不是只表现为误差线缺失
            if lo > sharpes[i] or hi < sharpes[i]:
                skipped_ci_stages.append(k)
                continue
            ci_brackets_point.add(i)
            valid_idx.append(i)
            err_lo.append(sharpes[i] - lo)
            err_hi.append(hi - sharpes[i])
            valid_centers.append(sharpes[i])
        if valid_idx:
            ax.errorbar(
                np.array(valid_idx),
                np.array(valid_centers),
                yerr=np.array([err_lo, err_hi]),
                fmt="none",
                ecolor="#333333",
                elinewidth=1.2,
                capsize=4,
                zorder=4,
            )
        if skipped_ci_stages:
            import warnings

            warnings.warn(
                "plot_sharpe_waterfall: dropped CIs not bracketing the "
                f"point estimate for stages={skipped_ci_stages}; rerun "
                "uncertainty backfill to refresh.",
                stacklevel=2,
            )

    # 数值标签始终位于上边缘之上，避免与 CI 误差线重叠
    for i, (bar, val) in enumerate(zip(bars, sharpes, strict=False)):
        # 只有 CI 实际覆盖点估计时才使用 ci_hi 作为锚点，参见上方
        # ci_brackets_point；否则过期 ``ci_hi`` 可能低于 ``val``，把标签拉进柱内
        if i in ci_brackets_point:
            top = ci_hi[stage_keys[i]]
        else:
            top = max(val, 0)
        offset = max(abs(top) * 0.04, 0.02)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top + offset,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    for i in range(1, len(sharpes)):
        delta = sharpes[i] - sharpes[i - 1]
        color = "#4CAF50" if delta >= 0 else "#F44336"
        sign = "+" if delta >= 0 else ""
        anchor = max(sharpes[i], sharpes[i - 1])
        offset = max(abs(anchor) * 0.12, 0.08)
        ax.annotate(
            f"{sign}{delta:.3f}",
            xy=(i - 0.5, anchor + offset),
            ha="center",
            fontsize=9,
            color=color,
            fontweight="bold",
        )

    for i, ann in enumerate(annotations):
        if ann:
            ax.text(
                i,
                -0.03,
                ann,
                ha="center",
                va="top",
                fontsize=8,
                color="gray",
                transform=ax.get_xaxis_transform(),
            )

    ax.axhline(0, color="#9E9E9E", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Lineage: Sharpe Through Pipeline Stages")

    # 使用对称留白，同时容纳正负区间及超出柱顶的误差线
    if ci_lo and ci_hi:
        lo_extents = [ci_lo[k] for k in stage_keys if k in ci_lo and ci_lo[k] is not None]
        hi_extents = [ci_hi[k] for k in stage_keys if k in ci_hi and ci_hi[k] is not None]
        all_lo = list(sharpes) + lo_extents
        all_hi = list(sharpes) + hi_extents
    else:
        all_lo = list(sharpes)
        all_hi = list(sharpes)
    lo_lim = min(all_lo + [0])
    hi_lim = max(all_hi + [0])
    span = hi_lim - lo_lim
    pad = max(span * 0.18, 0.15)
    ax.set_ylim(lo_lim - pad, hi_lim + pad)

    return fig


# ---------------------------------------------------------------------------
# 图 3：集中度曲线（top_k 分析）
# ---------------------------------------------------------------------------


def plot_concentration_curve(
    conc_df: pl.DataFrame,
    *,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """绘制集中度分析中的 Sharpe 与 top_k 关系。

    参数
    ----
    conc_df : pl.DataFrame
        来自 ``BacktestExplorer.concentration_curve()``。
    ax : plt.Axes, optional

    返回
    ----
    plt.Figure
    """
    if conc_df.is_empty():
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No concentration data", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    # 每个 top_k 的最佳 allocator
    best_per_k = conc_df.sort("sharpe", descending=True).group_by("top_k").first().sort("top_k")

    top_k = best_per_k["top_k"].to_numpy()
    sharpe = best_per_k["sharpe"].to_numpy()
    max_dd = best_per_k["max_drawdown"].to_numpy()
    allocators = best_per_k["allocator"].to_list()

    # Sharpe 曲线
    ax.plot(top_k, sharpe, "o-", color="#2196F3", linewidth=2, markersize=8, label="Sharpe")

    # 在每个点标注最佳 allocator
    for k, s, a in zip(top_k, sharpe, allocators, strict=False):
        ax.annotate(
            a.replace("_", " "),
            (k, s),
            textcoords="offset points",
            xytext=(0, 10),
            fontsize=7,
            ha="center",
            alpha=0.7,
        )

    # 标记最优点
    best_idx = np.argmax(sharpe)
    ax.scatter(
        [top_k[best_idx]],
        [sharpe[best_idx]],
        s=150,
        c="#FF9800",
        zorder=5,
        edgecolors="black",
        linewidths=1,
        label=f"Optimal k={top_k[best_idx]}",
    )

    # max drawdown 使用次坐标轴
    ax2 = ax.twinx()
    ax2.plot(top_k, max_dd, "s--", color="#F44336", alpha=0.6, markersize=6, label="Max DD")
    ax2.set_ylabel("Max Drawdown", color="#F44336")
    ax2.tick_params(axis="y", labelcolor="#F44336")

    ax.set_xlabel("Top K (Portfolio Concentration)")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Concentration Analysis: Sharpe vs Portfolio Size")
    ax.legend(loc="upper left", frameon=False)
    ax2.legend(loc="upper right", frameon=False)

    return fig


# ---------------------------------------------------------------------------
# 图 4：成本衰减曲线
# ---------------------------------------------------------------------------


def plot_cost_decay(
    explorer,
    *,
    protocol_cost_bps: float | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """绘制净 Sharpe 与总成本关系，并标注盈亏平衡点。

    参数
    ----
    explorer : BacktestExplorer
    protocol_cost_bps : float, optional
        setup.yaml 中的假设成本。
    ax : plt.Axes, optional

    返回
    ----
    plt.Figure
    """
    costs_df = explorer.cost_sensitivity()
    if costs_df.is_empty():
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No cost sensitivity data", ha="center", va="center")
        return fig

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    # 每个成本水平的最佳 Sharpe
    best_per_cost = (
        costs_df.sort("sharpe", descending=True).group_by("cost_bps").first().sort("cost_bps")
    )

    cost_bps = best_per_cost["cost_bps"].to_numpy()
    sharpe = best_per_cost["sharpe"].to_numpy()

    ax.plot(cost_bps, sharpe, "o-", color="#2196F3", linewidth=2, markersize=8)
    ax.fill_between(cost_bps, sharpe, alpha=0.1, color="#2196F3")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="-")

    # 通过插值估计盈亏平衡点
    if sharpe[0] > 0 and sharpe[-1] < 0:
        from scipy.interpolate import interp1d

        f = interp1d(sharpe, cost_bps)
        breakeven = float(f(0))
        ax.axvline(
            breakeven,
            color="#F44336",
            linestyle="--",
            alpha=0.7,
            label=f"Breakeven: {breakeven:.0f} bps",
        )
    elif sharpe[-1] >= 0:
        breakeven = float(cost_bps[-1])
        ax.annotate(
            f"Still positive at {breakeven:.0f} bps",
            xy=(breakeven, sharpe[-1]),
            fontsize=9,
            color="#4CAF50",
        )
    else:
        breakeven = None

    # 标注 protocol 成本
    if protocol_cost_bps is not None:
        ax.axvline(
            protocol_cost_bps,
            color="#4CAF50",
            linestyle=":",
            alpha=0.7,
            label=f"Protocol: {protocol_cost_bps:.0f} bps",
        )

        if breakeven is not None and protocol_cost_bps > 0:
            headroom = breakeven / protocol_cost_bps
            ax.annotate(
                f"Headroom: {headroom:.1f}×",
                xy=(protocol_cost_bps, sharpe[0] * 0.9),
                fontsize=10,
                fontweight="bold",
                color="#4CAF50",
            )

    ax.set_xlabel("Total Cost (bps per leg)")
    ax.set_ylabel("Net Sharpe Ratio")
    ax.set_title("Cost Sensitivity: Strategy Viability Under Friction")
    ax.legend(loc="upper right", frameon=False)

    return fig


# ---------------------------------------------------------------------------
# 图 5：权益与回撤双面板
# ---------------------------------------------------------------------------


def plot_equity_drawdown(
    daily_returns_path: Path,
    *,
    comparison_path: Path | None = None,
    labels: tuple[str, str] = ("Strategy", "Comparison"),
    ax: tuple[plt.Axes, plt.Axes] | None = None,
) -> plt.Figure:
    """双面板图：上方为累计收益，下方为回撤。

    参数
    ----
    daily_returns_path : Path
        包含 ``timestamp`` 与 ``daily_return`` 列的 parquet 文件。
    comparison_path : Path, optional
        用于叠加比较的第二条收益序列，例如成本前与成本后。
    labels : tuple[str, str]
        主序列与比较序列的标签。
    ax : tuple[plt.Axes, plt.Axes], optional

    返回
    ----
    plt.Figure
    """
    if ax is None:
        fig, (ax_eq, ax_dd) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, height_ratios=[2, 1])
    else:
        ax_eq, ax_dd = ax
        fig = ax_eq.figure

    def _load_and_compute(path: Path):
        df = pl.read_parquet(path).sort("timestamp")
        dates = df["timestamp"].to_numpy()
        rets = df["daily_return"].to_numpy()
        cum = np.cumprod(1 + rets)
        running_max = np.maximum.accumulate(cum)
        dd = cum / running_max - 1
        return dates, cum, dd

    dates, cum, dd = _load_and_compute(daily_returns_path)

    ax_eq.plot(dates, cum, color="#2196F3", linewidth=1.5, label=labels[0])
    ax_dd.fill_between(dates, dd, 0, color="#F44336", alpha=0.3)
    ax_dd.plot(dates, dd, color="#F44336", linewidth=0.8, label=labels[0])

    if comparison_path is not None and comparison_path.exists():
        dates2, cum2, dd2 = _load_and_compute(comparison_path)
        ax_eq.plot(dates2, cum2, color="#FF9800", linewidth=1.2, alpha=0.7, label=labels[1])
        ax_dd.plot(dates2, dd2, color="#FF9800", linewidth=0.8, alpha=0.7, label=labels[1])

    # 标注最差回撤
    worst_idx = np.argmin(dd)
    ax_dd.annotate(
        f"Max DD: {dd[worst_idx]:.1%}",
        xy=(dates[worst_idx], dd[worst_idx]),
        textcoords="offset points",
        xytext=(20, -10),
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#F44336"),
        color="#F44336",
    )

    ax_eq.set_ylabel("Cumulative Return")
    ax_eq.set_title("Equity Curve and Drawdown Profile")
    ax_eq.legend(loc="upper left", frameon=False)

    ax_dd.set_ylabel("Drawdown")
    ax_dd.set_xlabel("Date")
    ax_dd.legend(loc="lower left", frameon=False)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 图 6：Holdout 比较（配对哑铃图）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 评估文件写入与读取
# ---------------------------------------------------------------------------


def write_strategy_assessment(case_study: str, assessment: dict) -> Path:
    """将 strategy_assessment.json 写入案例结果目录。

    参数
    ----
    case_study : str
        案例 ID。
    assessment : dict
        包含首轮流水线结果的评估字典。

    返回
    ----
    Path
        写入文件的路径。
    """
    from utils.paths import get_case_study_dir

    results_dir = get_case_study_dir(case_study) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    assessment["generated_at"] = datetime.now(tz=UTC).isoformat()

    path = results_dir / "strategy_assessment.json"
    path.write_text(json.dumps(assessment, indent=2, default=str))
    return path


def load_strategy_assessment(
    case_study: str,
    *,
    verify_against_registry: bool = True,
) -> dict[str, Any]:
    """加载案例的 strategy_assessment.json。

    评估 JSON 是缓存后的汇总结果；registry 才是唯一事实来源，不能把 JSON 作为
    SSoT。``verify_against_registry`` 为 True（默认）时，函数检查评估中的
    ``champion`` 是否仍作为训练运行存在于 registry；若不存在则发出数据过期 warning。
    无论是否过期，函数都会返回 JSON，由调用方决定如何处理过期评估。

    参数
    ----
    case_study : str
    verify_against_registry : bool, default True
        为 True 时，若评估中的 champion 配置已不在 ``training_runs`` 中，则记录
        warning。典型原因是重新运行训练 sweep 后生成了新 hash，但未刷新评估 JSON。

    返回
    ----
    dict
        评估字典；找不到文件时返回空字典。
    """
    import sqlite3
    import warnings

    from utils.paths import get_case_study_dir

    path = get_case_study_dir(case_study) / "results" / "strategy_assessment.json"
    if not path.exists():
        return {}
    assessment = json.loads(path.read_text())

    if verify_against_registry and assessment:
        champion_source = assessment.get("champion", {}).get("source", "")
        primary_label = assessment.get("primary_label", "")
        if champion_source and "/" in champion_source and primary_label:
            family, config_name = champion_source.split("/", 1)
            db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
            if db_path.exists():
                con = sqlite3.connect(str(db_path))
                n = con.execute(
                    "SELECT COUNT(*) FROM training_runs "
                    "WHERE family = ? AND config_name = ? AND label = ?",
                    (family, config_name, primary_label),
                ).fetchone()[0]
                con.close()
                if n == 0:
                    warnings.warn(
                        f"strategy_assessment.json for '{case_study}' is STALE: "
                        f"champion {champion_source}/{primary_label} is not in the "
                        f"registry. Regenerate by running "
                        f"case_studies/{case_study}/*_strategy_analysis.py.",
                        stacklevel=2,
                    )
    return assessment


def load_all_assessments(
    case_studies: list[str] | None = None,
) -> dict[str, dict]:
    """加载全部案例的策略评估。

    供第 20 章汇总使用。

    返回
    ----
    dict[str, dict]
        以案例 ID 为键。
    """
    if case_studies is None:
        case_studies = [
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

    results = {}
    for cs in case_studies:
        v = load_strategy_assessment(cs)
        if v:
            results[cs] = v
    return results


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def compute_cost_bps(setup: dict) -> float:
    """根据案例 setup.yaml 计算单侧成本，单位为 bps。

    优先级：
    1. ``costs.per_leg_cost_bps_range``：已声明区间的平均值。
    2. ``costs.fee_schedule`` + ``costs.cost_tiers``：按 tier 加权的 taker/maker
       费率平均值，适用于加密资产等分层结构。
    3. 只包含 taker_bps/maker_bps 的 ``costs.fee_schedule``：简单平均。
    4. 回退到 ``10.0``：明确的最后手段。

    setup.yaml 是权威来源。只有案例未声明任何成本结构时才使用 10.0 的后备值；
    此类案例应标记为 setup.yaml 缺口，不能静默假设成本为 10 bps。

    加密资产说明：当前使用优先级 3。此前生成约 3.47 bps tier 加权结果的
    `cost_tiers` 配置块已在 commit `2b3bff1a` 的 setup.yaml 读取清理中删除。
    majors/alts 明细现在只存在于 YAML 行内注释，不是机器可读数据。清理后的配置
    有意使用简单平均 (taker+maker)/2 = 3.0 bps。若未来需要恢复 tier 加权平均，
    必须在 setup.yaml 中重新加入 `cost_tiers`。
    """
    costs = setup.get("costs", {}) or {}
    cost_range = costs.get("per_leg_cost_bps_range")
    if cost_range:
        return sum(cost_range) / len(cost_range)

    fee_schedule = costs.get("fee_schedule", {}) or {}
    cost_tiers = costs.get("cost_tiers", {}) or {}
    if cost_tiers:
        weighted_sum = 0.0
        total_symbols = 0
        for tier in cost_tiers.values():
            tier_fee = tier.get("fee_bps")
            tier_symbols = tier.get("symbols") or []
            if tier_fee is None or not tier_symbols:
                continue
            weighted_sum += tier_fee * len(tier_symbols)
            total_symbols += len(tier_symbols)
        if total_symbols:
            return weighted_sum / total_symbols

    taker = fee_schedule.get("taker_bps")
    maker = fee_schedule.get("maker_bps")
    if taker is not None and maker is not None:
        return (taker + maker) / 2
    if taker is not None:
        return taker
    if maker is not None:
        return maker

    return 10.0


def compute_search_risk_table(explorer) -> pl.DataFrame:
    """构建用于展示的搜索风险汇总表。

    参数
    ----
    explorer : BacktestExplorer

    返回
    ----
    pl.DataFrame
        用于展示的单列数据表。
    """
    ctx = explorer.search_context("signal")
    if not ctx:
        return pl.DataFrame()

    dsr = explorer.deflated_sharpe(stage="signal", top_n=1)
    dsr_pval = None
    dsr_sig = None
    if not dsr.is_empty() and "dsr_pvalue" in dsr.columns:
        row = dsr.row(0, named=True)
        dsr_pval = row.get("dsr_pvalue")
        dsr_sig = row.get("significant")

    rows = [
        {"metric": "Total signal backtests", "value": f"{ctx['total']:,}"},
        {"metric": "Champion Sharpe", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "90th percentile Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "Champion percentile", "value": f"{ctx['champion_percentile']:.1f}%"},
        {"metric": "% positive Sharpe", "value": f"{ctx['pct_positive']:.1f}%"},
    ]
    if dsr_pval is not None:
        rows.append({"metric": "DSR p-value", "value": f"{dsr_pval:.4f}"})
        rows.append({"metric": "DSR significant", "value": "Yes" if dsr_sig else "No"})

    return pl.DataFrame(rows)


def compute_operating_profile(lineage: dict, setup: dict) -> pl.DataFrame:
    """构建部署备忘录所需的运行画像表。

    参数
    ----
    lineage : dict
        来自 ``champion_lineage()``。
    setup : dict
        已加载的 setup.yaml。

    返回
    ----
    pl.DataFrame
    """
    # 从 lineage 与 setup 提取信息
    cadence = setup.get("evaluation_protocol", {}).get("rebalance_frequency", "monthly")
    top_k = None
    allocator = None
    worst_dd = None

    if "allocation" in lineage:
        top_k = lineage["allocation"].get("top_k")
        allocator = lineage["allocation"].get("allocator")

    # 查找所有阶段中的最差回撤
    for stage_data in lineage.values():
        dd = stage_data.get("max_drawdown")
        if dd is not None and (worst_dd is None or dd < worst_dd):
            worst_dd = dd

    cost_model = setup.get("cost_model", {})
    cost_bps = cost_model.get("per_leg_cost_bps", None)

    rows = [
        {"property": "Trading cadence", "value": cadence},
        {"property": "Portfolio concentration (top_k)", "value": str(top_k) if top_k else "—"},
        {"property": "Allocator", "value": (allocator or "—").replace("_", " ")},
        {"property": "Cost assumption", "value": f"{cost_bps} bps/leg" if cost_bps else "—"},
        {"property": "Worst drawdown", "value": f"{worst_dd:.1%}" if worst_dd else "—"},
    ]

    return pl.DataFrame(rows)


def classify_holdout_degradation(
    val_sharpe: float | None,
    hold_sharpe: float | None,
) -> str:
    """对 holdout 退化类型分类。

    返回 proportional、signal_lost、sign_flip、degenerate、evidence_gap 之一。
    """
    if val_sharpe is None or hold_sharpe is None:
        return "evidence_gap"
    if hold_sharpe < -0.1:
        return "sign_flip"
    if abs(hold_sharpe) < 0.05:
        return "signal_lost"
    if val_sharpe > 0 and hold_sharpe > 0:
        ratio = hold_sharpe / val_sharpe
        if ratio > 0.5:
            return "proportional"
        return "signal_lost"
    return "degenerate"


def build_all_synthesis(
    case_studies: list[str],
    explorers: dict,
    configs: dict[str, dict],
    ic_df: pl.DataFrame,
    bt_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    assessments: dict[str, dict],
    display_names: dict[str, str],
    asset_class_map: dict[str, str],
    freq_map: dict[str, str],
    pin_cost_risk_to_spine: frozenset[str] = frozenset(),
    allow_missing_spine: bool = False,
) -> dict[str, dict]:
    """为 all_synthesis.json 构建逐案例汇总字典。

    逐案例查询 registry 与 setup.yaml。返回以 case_study_id 为键的字典，内容包括
    meta、pipeline_summary、strategy_assessment、selection_flow、variant_analysis。

    ``pin_cost_risk_to_spine`` 列出 cost_sensitivity 与 risk_overlay 数值必须限定到
    spine（carrier）预测、不能在整个 registry 中汇总的案例。nasdaq 属于此类：
    其成本可行 ensemble carrier 提供 headline 成本与风险数值；完整标的池 sweep 行
    用于第 18/19 章的成本击败策略演示，不能混入跨案例比较。

    ``allow_missing_spine`` 仅用于测试环境放宽约束。为 True 时，若固定案例无法解析
    spine，例如 carrier 在带外登记且不在隔离测试 registry 中，则将 cost/risk 标记为
    不适用，不抛出异常。生产调用方保持 False，使真实缺失 carrier 时仍显式失败。
    """
    import contextlib

    from utils.paths import get_case_study_dir

    synthesis_dict = {}

    for cs in case_studies:
        explorer = explorers.get(cs)
        if explorer is None:
            continue
        setup = configs.get(cs, {})
        case_dir = get_case_study_dir(cs)
        display = display_names.get(cs, cs)

        # --- 元数据 ---
        universe = setup.get("universe", {})
        n_assets = universe.get("n_assets", 0) or len(universe.get("symbols", []))
        cost_bps = compute_cost_bps(setup)
        labels_cfg = setup.get("labels", {})

        # 若标签数据可用，则从中提取日期区间
        date_start, date_end = "", ""
        for labels_subdir in ["labels", "data/labels"]:
            labels_dir = case_dir / labels_subdir
            if labels_dir.exists():
                label_files = list(labels_dir.glob("*.parquet"))
                if label_files:
                    try:
                        lf = pl.scan_parquet(label_files[0])
                        cols = lf.collect_schema().names()
                        ts_col = (
                            "timestamp"
                            if "timestamp" in cols
                            else "date"
                            if "date" in cols
                            else None
                        )
                        if ts_col:
                            ts_df = lf.select(ts_col).collect()
                            if not ts_df.is_empty():
                                date_start = str(ts_df[ts_col].min())[:10]
                                date_end = str(ts_df[ts_col].max())[:10]
                    except Exception:
                        pass
                if date_start:
                    break

        meta = {
            "case_study_id": cs,
            "asset_class": asset_class_map.get(cs, "unknown"),
            "frequency": freq_map.get(cs, "daily"),
            "universe_size": n_assets,
            "date_range": [date_start, date_end],
            "primary_label": labels_cfg.get("primary", ""),
            "cadence": setup.get("decision", {}).get("cadence", ""),
            "cost_bps": cost_bps,
            "calendar": setup.get("decision", {}).get("calendar", ""),
            "timestamp": datetime.now(UTC).isoformat(),
        }

        # --- 模型：各模型族的最优 IC ---
        models_dict = {}
        cs_ic = ic_df.filter(pl.col("case_study") == display)
        if not cs_ic.is_empty():
            for row in cs_ic.iter_rows(named=True):
                models_dict[row["family"]] = {
                    "best_model": row.get("source", row["family"]),
                    "ic_mean": round(row["ic_best"], 4) if row["ic_best"] is not None else None,
                    "ic_mean_daily": (
                        round(row["ic_best_daily"], 4)
                        if row.get("ic_best_daily") is not None
                        else None
                    ),
                    "ic_std": None,
                    "n_folds": row.get("n_predictions", 0),
                }

        # --- 回测：信号阶段冠军 ---
        cs_bt = bt_df.filter(pl.col("case_study") == display)
        backtest_dict: dict[str, Any] = {}
        if not cs_bt.is_empty():
            r = cs_bt.row(0, named=True)
            backtest_dict = {
                "selection_stage": "signal",
                "best_source": r.get("best_source", ""),
                "spine_prediction_hash": r.get("spine_prediction_hash"),
                "ml_sharpe": round(r["signal_sharpe"], 4)
                if r["signal_sharpe"] is not None
                else None,
                "ew_sharpe": None,
                "ml_beats_ew": None,
                "max_dd": None,
                "total_return": None,
                "positive_sharpe": r["signal_sharpe"] is not None and r["signal_sharpe"] > 0,
            }

            # 补充 holdout 字段
            cs_ho = (
                holdout_df.filter(pl.col("cs_id") == cs)
                if not holdout_df.is_empty()
                else pl.DataFrame()
            )
            if not cs_ho.is_empty():
                ho = cs_ho.row(0, named=True)
                backtest_dict.update(
                    {
                        "holdout_available": True,
                        "holdout_best_source": f"{ho.get('family', '')}/{ho.get('config', '')}",
                        "holdout_ml_sharpe": round(ho["holdout_sharpe"], 4)
                        if ho["holdout_sharpe"] is not None
                        else None,
                        "holdout_positive_sharpe": ho["holdout_sharpe"] is not None
                        and ho["holdout_sharpe"] > 0,
                    }
                )
            else:
                backtest_dict.update(
                    {
                        "holdout_available": False,
                        "holdout_best_source": None,
                        "holdout_ml_sharpe": None,
                        "holdout_positive_sharpe": None,
                    }
                )

        # --- 资产配置 ---
        # 若 bt_df 包含 spine rank-1 prediction_hash，则将分析限定到该预测。
        # 如不固定，allocator 的逐方法 MAX 聚合会混入 registry 中的全部预测，
        # 导致图 20.7 与第 20 章正文表 20.5-20.7 使用不同预测结果。
        cs_bt_row = bt_df.filter(pl.col("case_study") == display)
        spine_pred = None
        if not cs_bt_row.is_empty() and "spine_prediction_hash" in cs_bt_row.columns:
            spine_pred = cs_bt_row["spine_prediction_hash"][0]
        # 仅统计 allocation 阶段。图 20.14 和表 20.6 在信号固定的条件下单独考察
        # allocator 层；风险叠加（第 19 章）属于下游环节，并在第 20.7 节讨论。
        # 若将其 Sharpe 纳入此处，会把风险叠加的贡献误计给 allocator，且与
        # 第 20.7 节重复计算。该口径与图注中的“allocation-stage Sharpe”以及
        # 05_portfolio_allocation 中固定 spine、仅考察 allocation 的计算一致。
        alloc_comp = explorer.compare_allocators(
            prediction_hash=spine_pred,
            stages=("allocation",),
        )
        alloc_dict: dict[str, Any] = {
            "best_allocator": "",
            "best_sharpe": None,
            "allocator_comparison": {},
        }
        if not alloc_comp.is_empty():
            # compare_allocators 默认按 avg_sharpe 排序；热力图与正文采用
            # best_sharpe 最高的 allocator，因此这里显式重新排序。
            _top = alloc_comp.sort("best_sharpe", descending=True).head(1)
            alloc_dict["best_allocator"] = _top["allocator"][0]
            alloc_dict["best_sharpe"] = round(float(_top["best_sharpe"][0]), 4)
            for row in alloc_comp.iter_rows(named=True):
                alloc_dict["allocator_comparison"][row["allocator"]] = round(
                    float(row["best_sharpe"]), 4
                )

        # --- 成本 ---
        # 固定 spine 的案例必须基于 spine 预测计算成本与风险。若此处回退到 None，
        # 会聚合全标的池记录，恰好引入该固定机制要阻止的“成本击败演示”数据泄漏。
        # 因此应显式报错，不能静默放宽口径。
        skip_cost_risk = False
        if cs in pin_cost_risk_to_spine and spine_pred is None:
            if not allow_missing_spine:
                raise ValueError(
                    f"{cs!r} is pinned to the spine prediction for cost/risk, but no "
                    f"spine_prediction_hash resolved (empty backtest row or missing "
                    f"column); refusing to silently pool full-universe cost/risk rows."
                )
            # 测试模式例外：固定 carrier 在带外登记（例如 Nasdaq 的成本可行
            # ensemble），隔离测试 registry 因而没有可用于解析 spine 的 carrier 记录。
            # 此时将成本/风险标记为不适用，不聚合全标的池记录；生产环境中
            # allow_missing_spine=False，仍由上面的异常阻止同类数据泄漏。
            skip_cost_risk = True
        cost_risk_pred = spine_pred if cs in pin_cost_risk_to_spine else None
        cost_df = (
            pl.DataFrame()
            if skip_cost_risk
            else explorer.cost_sensitivity(prediction_hash=cost_risk_pred)
        )
        costs_dict: dict[str, Any] = {
            "actual_bps": cost_bps,
            "breakeven_bps": None,
            "survives_costs": None,
            "gross_sharpe_at_zero": None,
            "net_sharpe_at_actual": None,
            "capacity_usd_10pct": None,
        }
        if not cost_df.is_empty():
            # 零成本包络：尚未计入任何成本时可实现的最高 Sharpe，对应成本瀑布图的
            # 毛收益端，并与 ``net_sharpe_at_actual`` 使用同一成本 sweep 和统计范围。
            # 两者均为跨配置取最大值的包络，因此按定义 gross >= net；成本上升只会
            # 降低各配置的 Sharpe。
            zero_rows = cost_df.filter(pl.col("cost_bps") == 0)
            if not zero_rows.is_empty():
                costs_dict["gross_sharpe_at_zero"] = round(float(zero_rows["sharpe"].max()), 4)

            available = sorted(cost_df["cost_bps"].unique().to_list())
            match_bps = None
            for lvl in available:
                if lvl >= cost_bps:
                    match_bps = lvl
                    break
            if match_bps is None and available:
                match_bps = available[-1]

            if match_bps is not None:
                matched = cost_df.filter(pl.col("cost_bps") == match_bps)
                if not matched.is_empty():
                    net_sr = float(matched["sharpe"].max())
                    costs_dict["net_sharpe_at_actual"] = round(net_sr, 4)
                    costs_dict["survives_costs"] = net_sr > 0

            best_per_cost = (
                cost_df.group_by("cost_bps").agg(sharpe=pl.col("sharpe").max()).sort("cost_bps")
            )
            for row in best_per_cost.iter_rows(named=True):
                if row["sharpe"] is not None and row["sharpe"] <= 0:
                    costs_dict["breakeven_bps"] = row["cost_bps"]
                    break
            else:
                if not best_per_cost.is_empty():
                    costs_dict["breakeven_bps"] = float(best_per_cost["cost_bps"].max()) + 10

        # --- 风险 ---
        risk_df = (
            pl.DataFrame()
            if skip_cost_risk
            else explorer.risk_impact(prediction_hash=cost_risk_pred)
        )
        risk_dict: dict[str, Any] = {
            "best_overlay": "none",
            "baseline_sharpe": 0,
            "baseline_max_dd": 0,
            "managed_sharpe": None,
            "managed_max_dd": None,
            "overlay_sharpe_delta": None,
            "worst_drawdown_pct": 0,
            "var_95": 0,
            "cvar_95": 0,
            "overlay_count": 0,
        }
        if not risk_df.is_empty():
            if "baseline_sharpe" in risk_df.columns:
                bs = risk_df["baseline_sharpe"].drop_nulls()
                if len(bs) > 0:
                    risk_dict["baseline_sharpe"] = round(float(bs[0]), 4)

            best_risk = risk_df.sort("sharpe", descending=True).head(1)
            risk_dict["best_overlay"] = best_risk["risk_name"][0]
            risk_dict["managed_sharpe"] = round(float(best_risk["sharpe"][0]), 4)
            risk_dict["managed_max_dd"] = round(float(best_risk["max_drawdown"][0] or 0), 4)
            risk_dict["overlay_sharpe_delta"] = round(
                risk_dict["managed_sharpe"] - risk_dict["baseline_sharpe"], 4
            )
            risk_dict["overlay_count"] = len(risk_df)

        # --- 标签（来自 setup.yaml）---
        labels_dict = {
            "primary": labels_cfg.get("primary", ""),
            "variants": labels_cfg.get("variants", []),
            "n_obs": 0,
            "mean": 0,
            "std": 0,
            "hit_rate": 0,
        }

        # --- 特征（按 features 目录统计）---
        n_financial = 0
        n_temporal = 0
        for feat_subdir in ["features", "data/features"]:
            feat_dir = case_dir / feat_subdir
            if feat_dir.exists():
                fin_path = feat_dir / "financial.parquet"
                if fin_path.exists():
                    with contextlib.suppress(Exception):
                        n_financial = len(pl.read_parquet_schema(fin_path)) - 2
                temp_path = feat_dir / "model_based.parquet"
                if temp_path.exists():
                    with contextlib.suppress(Exception):
                        n_temporal = len(pl.read_parquet_schema(temp_path)) - 2
                if n_financial > 0:
                    break

        features_dict = {
            "financial": n_financial,
            "temporal": n_temporal,
            "total": n_financial + n_temporal,
            "passed_eval": n_financial + n_temporal,
            "top_3_by_ic": [],
        }

        # --- 选择流程 ---
        best_model_source = backtest_dict.get("best_source", "")
        selection_flow = {
            "validation_selected_label": labels_cfg.get("primary", ""),
            "selection_origin": None,
            "selected_model_id": best_model_source.split("/")[-1] if best_model_source else "",
        }

        # --- 策略评估 ---
        cs_assessment = assessments.get(cs, {})

        # --- 组装结果 ---
        synthesis_dict[cs] = {
            "meta": meta,
            "pipeline_summary": {
                "labels": labels_dict,
                "features": features_dict,
                "models": models_dict,
                "backtest": backtest_dict,
                "allocation": alloc_dict,
                "costs": costs_dict,
                "risk": risk_dict,
            },
            "strategy_assessment": cs_assessment if cs_assessment else None,
            "selection_flow": selection_flow,
            "variant_analysis": {},
            "signal_sweep": {},
            "next_steps": [],
            "key_findings": [],
        }

    return synthesis_dict


def _family_color_map() -> dict[str, str]:
    """返回模型族统一使用的配色映射。"""
    return {
        "linear": "#4CAF50",
        "gbm": "#FF9800",
        "tabular_dl": "#2196F3",
        "deep_learning": "#9C27B0",
        "latent_factors": "#E91E63",
        "causal_dml": "#795548",
    }
