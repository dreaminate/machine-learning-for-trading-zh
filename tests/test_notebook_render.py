"""笔记本渲染诊断的回归测试。"""

import sqlite3

import polars as pl
import pytest

from case_studies.utils import notebook_render
from case_studies.utils.conformal import (
    holdout_conformal_embargo_steps,
    walk_forward_conformal_coverage,
)
from case_studies.utils.registry.store import _open_registry


def test_conformal_diagnostic_excludes_partial_and_orders_folds_chronologically(
    tmp_path, monkeypatch
):
    """该行描述的是模型族全历史 IC 最高的配置，而非仅覆盖部分历史的配置。"""
    run_log = tmp_path / "run_log"
    pred_dir = run_log / "predictions"
    pred_dir.mkdir(parents=True)
    db_path = run_log / "registry.db"

    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY,
                family TEXT,
                config_name TEXT,
                label TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY,
                training_hash TEXT,
                split TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY,
                ic_mean_daily REAL,
                ic_n_days REAL
            );
            """
        )
        db.executemany(
            "INSERT INTO training_runs VALUES (?, 'gbm', ?, 'fwd_ret_5d')",
            [("train_partial", "partial"), ("train_full", "full")],
        )
        db.executemany(
            "INSERT INTO prediction_sets VALUES (?, ?, 'validation')",
            [("pred_partial", "train_partial"), ("pred_full", "train_full")],
        )
        db.executemany(
            "INSERT INTO prediction_metrics VALUES (?, ?, ?)",
            [("pred_partial", 0.20, 1.0), ("pred_full", 0.05, 2.0)],
        )

    for prediction_hash in ("pred_partial", "pred_full"):
        path = pred_dir / prediction_hash
        path.mkdir()
        _write_panel(path, {"AAA": [0.1] * 80, "BBB": [0.1] * 80})

    monkeypatch.setattr(notebook_render, "registry_path", lambda _case_study: db_path)
    result = notebook_render.conformal_coverage_diagnostic(
        "test", label="fwd_ret_5d", embargo_steps=1
    )

    assert result["config_name"].unique().to_list() == ["full"]
    assert result["nominal_level"].to_list() == [0.80, 0.90, 0.95]
    # 在同一 panel 上，名义水平更宽时覆盖的决策不能更少。
    coverage = result["empirical_coverage"].to_list()
    assert coverage == sorted(coverage)


def _single_config_registry(tmp_path):
    """包含一个全历史验证配置、可供预测使用的注册表。"""
    run_log = tmp_path / "run_log"
    pred_dir = run_log / "predictions" / "pred_only"
    pred_dir.mkdir(parents=True)
    db_path = run_log / "registry.db"
    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean_daily REAL, ic_n_days REAL
            );
            """
        )
        db.execute("INSERT INTO training_runs VALUES ('t', 'gbm', 'only', 'fwd_ret_5d')")
        db.execute("INSERT INTO prediction_sets VALUES ('pred_only', 't', 'validation')")
        db.execute("INSERT INTO prediction_metrics VALUES ('pred_only', 0.1, 2.0)")
    return db_path, pred_dir


def _write_panel(pred_dir, panel: dict[str, list[float]]):
    """每个 (day, symbol) 一行，`y_true - y_score` 取自 `panel`。

    每个实体提供相同数量的残差，因此日期网格就是行索引，h 步 embargo 即回退 h 天。
    `fold_id` 将较晚的一半标为 0、较早的一半标为 1；若读者将折编号视作时间顺序，
    就会把 panel 的顺序弄反。
    """
    lengths = {len(values) for values in panel.values()}
    assert len(lengths) == 1, "every symbol supplies the same number of steps"
    steps = lengths.pop()
    days = [f"2020-{1 + step // 28:02d}-{1 + step % 28:02d}" for step in range(steps)]
    # `y_score` 逐步上升，使结果存在一定分布范围，可据此对宽度进行归一化；残差仍完全符合 `panel`，
    # 因为 `y_true` 是据此构造的。
    scores = [float(step) / steps for step in range(steps)]
    pl.DataFrame(
        {
            "timestamp": [day for day in days for _ in panel],
            "symbol": [symbol for _ in days for symbol in panel],
            "y_true": [
                scores[step] + panel[symbol][step] for step in range(steps) for symbol in panel
            ],
            "y_score": [scores[step] for step in range(steps) for _ in panel],
            "fold_id": [1 if step < steps // 2 else 0 for step in range(steps) for _ in panel],
        }
    ).write_parquet(pred_dir / "predictions.parquet")


def test_the_diagnostic_reports_the_walk_forward_estimator(tmp_path, monkeypatch):
    """笔记本打印出的数值应与 sizing widths 产生的数值一致。

    使用同一制品上的 `walk_forward_conformal_coverage` 结果进行断言，而不是与常数比较，因为要固定的
    正是两者采用同一测量方法：诊断此前会另跑一个估计器——合并数据、只用最早折、不做 embargo——
    并将它的覆盖率当作策略的覆盖率打印出来。
    """
    db_path, pred_dir = _single_config_registry(tmp_path)
    panel = {"CALM": [0.1] * 80, "WILD": [10.0] * 80}
    _write_panel(pred_dir, panel)
    monkeypatch.setattr(notebook_render, "registry_path", lambda _cs: db_path)

    result = notebook_render.conformal_coverage_diagnostic(
        "test", label="fwd_ret_5d", levels=(0.80,), embargo_steps=1
    )
    expected = walk_forward_conformal_coverage(
        pl.read_parquet(pred_dir / "predictions.parquet"), levels=(0.80,), embargo_steps=1
    )

    assert result.height == 1
    assert result.row(0, named=True) == {"family": "gbm", "config_name": "only", **expected[0]}


def test_the_embargo_defaults_to_the_reviewed_horizon_for_the_label(tmp_path, monkeypatch):
    """调用方未指定 embargo 时，应使用该标签自身的 horizon，而非 0。

    `compute_conformal_widths` 读取的就是经过审阅的表，因此覆盖率图及其描述的宽度不会因 embargo
    使用了哪个 horizon 而彼此不一致。
    """
    db_path, pred_dir = _single_config_registry(tmp_path)
    _write_panel(pred_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(notebook_render, "registry_path", lambda _cs: db_path)

    reviewed = holdout_conformal_embargo_steps("etfs", "fwd_ret_5d")
    assert reviewed == 5
    defaulted = notebook_render.conformal_coverage_diagnostic(
        "etfs", label="fwd_ret_5d", levels=(0.80,)
    )
    explicit = notebook_render.conformal_coverage_diagnostic(
        "etfs", label="fwd_ret_5d", levels=(0.80,), embargo_steps=reviewed
    )
    assert defaulted.equals(explicit)
    assert not defaulted.equals(
        notebook_render.conformal_coverage_diagnostic(
            "etfs", label="fwd_ret_5d", levels=(0.80,), embargo_steps=1
        )
    )


def _empty_registry(tmp_path):
    """具有生产环境 schema 且所有表都没有行的注册表。

    通过生产环境的 opener 创建，而非手写一个子集，也不只执行 `REGISTRY_SCHEMA_SQL`：这些 reader
    使用的若干列——包括 `ic_mean_daily` 及其 HAC 区间——由 `_declare_uncertainty_columns` 添加，
    而非 CREATE TABLE 语句添加。若 reader 在不完整夹具中访问其中某列，就会出现 OperationalError；
    这其实是夹具有缺陷，却伪装成被测约定有问题。
    """
    _open_registry(tmp_path).close()
    return tmp_path / "run_log" / "registry.db"


# 各注册表 reader、笔记本会从中选择的列，以及调用 reader 所需的参数。
# 三者放在一起测试，因为它们以相同方式失败；读者会在填充这些内容的阶段运行前，
# 于同一本笔记本中遇到这三者。
EMPTY_FRAME_READERS = [
    (
        "selection_adjusted_leader_table",
        {"stage": "signal"},
        ("family", "config_name", "sharpe", "dsr", "pbo", "k_variants"),
    ),
    (
        "holdout_decay_table",
        {"label": "fwd_ret_21d"},
        ("family", "config_name", "val_ic", "ho_ic", "decay_pp"),
    ),
    (
        "conformal_coverage_diagnostic",
        {"label": "fwd_ret_21d"},
        (
            "family",
            "config_name",
            "nominal_level",
            "empirical_coverage",
            "n_test",
            "n_uncalibrated",
        ),
    ),
]


@pytest.mark.parametrize("reader, kwargs, columns", EMPTY_FRAME_READERS, ids=lambda v: str(v)[:40])
def test_a_registry_reader_keeps_its_columns_when_it_has_no_rows(
    tmp_path, monkeypatch, reader, kwargs, columns
):
    """调用方会从这些数据帧中选择列，因此即使结果为空，也必须保留列名。

    每个案例研究的模型分析笔记本都会在回测阶段运行前读取这三项，因为这是读者依次学习笔记本的顺序。
    若只返回空的 `pl.DataFrame()`，下一行 `.select("family", ...)` 就会触发 ColumnNotFoundError；
    读者会以为是笔记本有缺陷，而非尚未运行该阶段。这正是 `etfs/13_model_analysis` 在全新注册表上出错的原因。
    """
    db_path = _empty_registry(tmp_path)
    monkeypatch.setattr(notebook_render, "registry_path", lambda _case_study: db_path)

    table = getattr(notebook_render, reader)("etfs", **kwargs)

    assert table.is_empty()
    assert table.select(*columns).is_empty()


@pytest.mark.parametrize("reader, kwargs, columns", EMPTY_FRAME_READERS, ids=lambda v: str(v)[:40])
def test_a_registry_reader_keeps_its_columns_when_there_is_no_registry(
    tmp_path, monkeypatch, reader, kwargs, columns
):
    """另一个空结果路径也必须遵守相同约定，不能出现不一致。

    查询结果为空时返回带列的数据帧，而文件缺失时却不返回列，这会使调用方得到的数据帧形状取决于
    找到的是哪一种“空”。
    """
    monkeypatch.setattr(
        notebook_render, "registry_path", lambda _case_study: tmp_path / "absent" / "registry.db"
    )

    table = getattr(notebook_render, reader)("etfs", **kwargs)

    assert table.is_empty()
    assert table.select(*columns).is_empty()
