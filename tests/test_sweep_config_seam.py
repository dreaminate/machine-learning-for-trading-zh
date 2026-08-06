"""检测第 16 至 19 章基于 ``setup.yaml`` 的扫描加载器是否发生契约漂移。

本文件固定 ``case_studies/{cs}/config/setup.yaml::backtest.sweep`` 与
``case_studies.utils.sweep_config`` 辅助函数之间的契约：

1. **加载器结构**：``load_sweep`` 及 ``*_for``、``get_*`` 辅助函数应为已迁移
   案例返回预期的类型和值。
2. **Registry 对账**：声明的扫描空间应覆盖 ``labels.{primary, variants}`` 中
   每个标签排名第一的 ``(method, top_k)``。
3. **隔离策略**：V3/V4 已废弃类别（信号阶段的 ``score_weighted_top_k`` 与
   ``cross_sectional_percentile``）不得出现在声明的扫描空间中。

9 个案例均已提供 ``backtest.sweep``，因此 ``MIGRATED_CASES`` 现在包含全部案例。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml

from case_studies.utils.sweep_config import (
    get_allocators,
    get_cost_grid_bps,
    get_entry_schemes_for,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_k_values_for,
    load_sweep,
)
from utils import CASE_STUDIES_DIR

# 所有案例的 setup.yaml 均包含 ``backtest.sweep`` 配置块。
MIGRATED_CASES: tuple[str, ...] = (
    "us_firm_characteristics",
    "etfs",
    "fx_pairs",
    "cme_futures",
    "nasdaq100_microstructure",
    "us_equities_panel",
    "sp500_equity_option_analytics",
    "crypto_perps_funding",
    "sp500_options",
)

# 以下信号阶段方法不得出现在声明的扫描空间中。它们对应 V3/V4 隔离清单：
# ``score_weighted_top_k`` 是第 17 章的分配器，不是信号方案；
# ``cross_sectional_percentile`` 已在 V3 清理时停用。
QUARANTINED_SIGNAL_METHODS: frozenset[str] = frozenset(
    {"score_weighted_top_k", "cross_sectional_percentile"}
)


# ---------------------------------------------------------------------------
# 加载器契约：us_firm_characteristics（首个完成迁移的案例）
# ---------------------------------------------------------------------------


class TestUsFirmLoader:
    """固定 us_firm_characteristics 的加载器输出。"""

    CS = "us_firm_characteristics"

    def test_load_sweep_returns_expected_keys(self):
        sweep = load_sweep(self.CS)
        assert set(sweep.keys()) >= {
            "top_k_grid",
            "allocators",
            "cost_grid_bps",
            "risk_controls",
        }

    @pytest.mark.parametrize("label", ["fwd_ret_1m", "fwd_ret_1m_win", "fwd_class_1m"])
    def test_top_k_grid_per_label(self, label):
        assert get_top_k_values_for(self.CS, label, n_assets=2500) == [5, 10, 20, 50]

    @pytest.mark.parametrize("label", ["fwd_ret_1m", "fwd_ret_1m_win", "fwd_class_1m"])
    def test_entry_schemes_per_label(self, label):
        schemes = get_entry_schemes_for(self.CS, label, n_assets=2500, long_short=True)
        # 必须与 setup.yaml 声明的四个 equal_weight_top_k 方案完全一致。
        assert [s["method"] for s in schemes] == ["equal_weight_top_k"] * 4
        assert [s["top_k"] for s in schemes] == [5, 10, 20, 50]
        assert all(s["long_short"] is True for s in schemes)

    def test_allocators_strip_name(self):
        allocators = get_allocators(self.CS)
        methods = [a["method"] for a in allocators]
        # us_firm 是仅含收益率的公司特征面板，不提供逐标的价格序列，因此有意排除
        # 基于矩估计的分配器（inverse_vol、risk_parity、hrp、mvo_ledoit_wolf），
        # 只声明无需回看窗口的分配器（参见 setup.yaml 的 allocators 配置块）。
        assert methods == [
            "equal_weight",
            "score_weighted",
            "conformal_weighted",
        ]
        # 分配器字典不应包含供人阅读的 ``name`` 键；spec hash 必须基于调度器实际
        # 接收的数据结构计算。
        assert all("name" not in a for a in allocators)

    def test_cost_grid_bps(self):
        assert get_cost_grid_bps(self.CS) == [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50]

    def test_risk_control_counts(self):
        # 持仓级网格：stop_loss (4) + trailing_stop (7) + time_exit (3) = 14
        assert len(get_position_risk_controls(self.CS)) == 14
        # 组合级 overlay 已于 2026-05-17 从所有 setup.yaml 中移除；目前只保留
        # 持仓级风控。
        assert len(get_portfolio_risk_controls(self.CS)) == 0


# ---------------------------------------------------------------------------
# 隔离策略：任何声明的扫描空间都不得包含 V3/V4 已停用类别
# ---------------------------------------------------------------------------


class TestQuarantinePolicy:
    """声明的扫描空间不得包含 V3/V4 已停用的选样类别。"""

    @pytest.mark.parametrize("case_study", MIGRATED_CASES)
    def test_no_score_weighted_top_k_in_signal_sweep(self, case_study):
        sweep = load_sweep(case_study)
        # ``score_weighted_top_k`` 不应作为 top_k_grid、percentile_grid 或
        # quantile_grid 的扫描轴；它只能出现在 ``allocators`` 中。
        # 被测对象是合成后的入场方案。
        for label in (
            (sweep.get("top_k_grid") or {}).keys()
            | (sweep.get("percentile_grid") or {}).keys()
            | (sweep.get("quantile_grid") or {}).keys()
        ):
            schemes = get_entry_schemes_for(case_study, label, n_assets=10_000, long_short=False)
            methods = {s["method"] for s in schemes}
            assert methods.isdisjoint(QUARANTINED_SIGNAL_METHODS), (
                f"{case_study}/{label}: quarantined signal method appeared: "
                f"{methods & QUARANTINED_SIGNAL_METHODS}"
            )


# ---------------------------------------------------------------------------
# Registry 对账：声明的扫描空间覆盖每个 (案例, 标签) 的第一名
# ---------------------------------------------------------------------------


def _registry_path(case_study: str) -> Path:
    return CASE_STUDIES_DIR / case_study / "run_log" / "registry.db"


def _labels_for(case_study: str) -> list[str]:
    setup = yaml.safe_load((CASE_STUDIES_DIR / case_study / "config" / "setup.yaml").read_text())
    labels_block = setup.get("labels") or {}
    primary = labels_block.get("primary")
    variants = labels_block.get("variants") or []
    return [primary, *variants] if primary else list(variants)


class TestRegistryReconciliation:
    """对 ``setup.yaml::labels.{primary,variants}`` 中的每个标签，
    ``backtest_runs`` 信号阶段排名第一的记录所用 ``(method, top_k)`` 必须属于
    已声明的扫描空间。

    如果某案例的 registry 尚无信号阶段记录（例如刚完成 registry 清理），则跳过；
    此时没有可供对账的结果。各案例完成第 16 至 19 章收尾后，排名第一的记录应重新
    出现，本测试也应随之通过。
    """

    @pytest.mark.parametrize("case_study", MIGRATED_CASES)
    def test_rank1_signal_method_in_declared_sweep(self, case_study):
        reg_path = _registry_path(case_study)
        if not reg_path.exists():
            pytest.skip(f"{case_study}: registry.db not present")

        sweep = load_sweep(case_study)
        top_k_by_label = sweep.get("top_k_grid") or {}
        qnt_by_label = sweep.get("quantile_grid") or {}
        pct_by_label = sweep.get("percentile_grid") or {}

        labels = _labels_for(case_study)
        with sqlite3.connect(reg_path) as conn:
            cur = conn.cursor()
            for label in labels:
                row = cur.execute(
                    """
                    SELECT json_extract(r.spec_json, '$.strategy.signal.method'),
                           json_extract(r.spec_json, '$.strategy.signal.top_k'),
                           json_extract(r.spec_json, '$.strategy.signal.n_quantiles'),
                           json_extract(r.spec_json, '$.strategy.signal.max_slots'),
                           bm.sharpe
                    FROM backtest_metrics bm
                    JOIN backtest_runs r ON r.backtest_hash = bm.backtest_hash
                    JOIN prediction_sets p ON p.prediction_hash = r.prediction_hash
                    JOIN training_runs t ON t.training_hash = p.training_hash
                    WHERE t.label = ? AND p.split = 'validation' AND r.stage = 'signal'
                    ORDER BY bm.sharpe DESC LIMIT 1
                    """,
                    (label,),
                ).fetchone()
                if row is None:
                    pytest.skip(f"{case_study}/{label}: no signal-stage rows in registry")

                method, top_k, n_quantiles, max_slots, _sharpe = row
                if method == "equal_weight_top_k":
                    declared_ks = list(top_k_by_label.get(label, []))
                    assert top_k in declared_ks, (
                        f"{case_study}/{label}: registry rank-1 top_k={top_k} "
                        f"not in declared top_k_grid={declared_ks}"
                    )
                elif method == "slot_persistent_signal_exit":
                    # slot 机制信号（nasdaq100 v4 微观结构扫描）。slot 本身就是配置
                    # 结果，因此扫描参数为 ``max_slots``（声明在 ``signal_nasdaq100``
                    # 配置块下），而不是 top_k 或 n_quantiles。
                    declared_slots = list(
                        (sweep.get("signal_nasdaq100") or {}).get("max_slots", [])
                    )
                    assert max_slots in declared_slots, (
                        f"{case_study}/{label}: registry rank-1 max_slots={max_slots} "
                        f"not in declared signal_nasdaq100.max_slots={declared_slots}"
                    )
                elif method in ("quintile_long_short", "decile_long_short"):
                    declared_qs = list(qnt_by_label.get(label, []))
                    assert n_quantiles in declared_qs, (
                        f"{case_study}/{label}: registry rank-1 n_quantiles="
                        f"{n_quantiles} not in declared quantile_grid={declared_qs}"
                    )
                elif method in QUARANTINED_SIGNAL_METHODS:
                    # registry 中仍有 V3/V4 遗留记录，说明该 (case_study, label)
                    # 尚未执行第 16 至 19 章的扫描清理。此处跳过而不判定失败；清理后，
                    # 第一名方法会恢复为规范取值，并由上方断言接管检查。
                    pytest.skip(
                        f"{case_study}/{label}: rank-1 is {method!r} (V3/V4 "
                        f"quarantine class). Registry cleanup pending; "
                        f"re-rank after task-6/task-7 land."
                    )
                else:
                    pytest.fail(
                        f"{case_study}/{label}: rank-1 method {method!r} is "
                        f"unrecognized by the seam test — extend the test or "
                        f"the loader."
                    )
