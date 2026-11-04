"""指标表的结构不得取决于此前写入过哪些内容。

``_upsert_wide_metrics`` 首次遇到未知指标名时会新增一列。这让案例研究能够登记自己的辅助指标，也导致不同注册表的 schema 不一致：从未登记过回测的注册表中，``backtest_metrics`` 有 22 列；登记过回测的注册表中则有 37 列。所有读取置信区间的笔记本都会报错：

    OperationalError: no such column: m.sharpe_ci95_lo

这个错误恰好发生在重置后新建的注册表中，也就是重建流程的起点。现在会在打开注册表时声明生产者输出的列集合；若生产者新增了声明中未包含的键，本组测试就会失败。
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from case_studies.utils.registry.store import _open_registry

METRIC_TABLES = ("backtest_metrics", "backtest_fold_metrics", "prediction_metrics")


@pytest.fixture
def registry(tmp_path):
    db = _open_registry(tmp_path)
    yield db
    db.close()


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


class TestAnEmptyRegistryHasItsFullShape:
    @pytest.mark.parametrize(
        ("table", "band"),
        [
            ("backtest_metrics", "sharpe_ci95_lo"),
            ("backtest_fold_metrics", "sharpe_ci95_lo"),
            ("prediction_metrics", "ic_ci_lo"),
        ],
    )
    def test_a_band_column_exists_before_anything_is_written(self, registry, table, band):
        assert registry.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert band in _columns(registry, table)

    def test_the_query_that_failed_on_a_reset_registry_runs(self, registry):
        """对空注册表执行所有 NN_backtest 笔记本所用的 leader 查询结构。"""
        registry.execute(
            """
            SELECT m.sharpe, m.sharpe_ci95_lo, m.sharpe_ci95_hi, m.psr_pvalue
            FROM backtest_metrics m
            JOIN backtest_runs b ON b.backtest_hash = m.backtest_hash
            WHERE b.stage = 'signal'
            """
        ).fetchall()

    def test_reopening_a_registry_declares_nothing_twice(self, tmp_path):
        first = _open_registry(tmp_path)
        shape = {table: _columns(first, table) for table in METRIC_TABLES}
        first.close()

        second = _open_registry(tmp_path)
        try:
            assert {table: _columns(second, table) for table in METRIC_TABLES} == shape
        finally:
            second.close()


class TestTheDeclarationCoversWhatTheProducersEmit:
    """声明内容是对生产者字段的副本；若没有本测试，它就可能悄然过时。"""

    def test_backtest_uncertainty_keys_are_all_declared(self, registry):
        from case_studies.utils.uncertainty import compute_backtest_uncertainty

        generator = np.random.default_rng(0)
        produced = compute_backtest_uncertainty(
            generator.normal(scale=0.01, size=500), periods_per_year=252, n_boot=50
        )

        assert produced, "the producer returned nothing, so this test would pass vacuously"
        for table in ("backtest_metrics", "backtest_fold_metrics"):
            assert set(produced) <= _columns(registry, table), (
                f"{table} cannot hold {sorted(set(produced) - _columns(registry, table))}; add "
                "them to _DECLARED_METRIC_COLUMNS in case_studies/utils/registry/store.py"
            )

    def test_the_ic_and_auc_blocks_are_all_declared(self, registry):
        """直接从源码读取键名，因为生成这些指标需要已经拟合的预测集。"""
        import ast
        import inspect

        from case_studies.utils.registry import metrics

        emitted = {
            key.value
            for node in ast.walk(ast.parse(inspect.getsource(metrics)))
            if isinstance(node, ast.Dict)
            for key in node.keys
            if isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and key.value.startswith(("ic_", "auc_"))
        }

        assert len(emitted) > 20, f"only found {len(emitted)} keys; the scan stopped working"
        assert emitted <= _columns(registry, "prediction_metrics"), (
            "prediction_metrics cannot hold "
            f"{sorted(emitted - _columns(registry, 'prediction_metrics'))}"
        )


def test_an_unknown_metric_is_still_added_on_write(registry):
    """保留自动添加功能：案例研究自身的辅助指标不属于任何预先声明的字段。"""
    from case_studies.utils.registry.store import _upsert_wide_metrics

    # 本测试检查的是 ALTER，而非引用完整性；若构建真实插入所需的 run -> prediction
    # -> training 链，测试对象就会变成夹具本身。
    registry.execute("PRAGMA foreign_keys=OFF")
    _upsert_wide_metrics(
        registry, "backtest_metrics", {"backtest_hash": "bt1"}, {"cumulative_hedge_cost": 12.5}
    )

    assert registry.execute(
        "SELECT cumulative_hedge_cost FROM backtest_metrics WHERE backtest_hash = 'bt1'"
    ).fetchone() == (12.5,)
