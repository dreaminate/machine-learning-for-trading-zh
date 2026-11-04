"""被排除的预测不能设定覆盖率门槛，也不能导致整个模型族消失。

`load_model_ic` 只保留 `ic_n_days` 等于其 `(split, family, label)` 组内最大值的行，随后
`load_best_ic_per_family` 再为每个模型族选取 IC 最高的行。如果调用方需要删除某些行——
通常是因为代次退役，而 metrics catalog 不记录 lineage——在上述任一操作之后都无法正确处理：

* 在覆盖率门槛之后才删除，会让被排除行继续设定最大值。如果已退役的代次恰好覆盖率最高，
  该模型族所有仍有效的行都会低于门槛，甚至会在应用排除项之前就变为空。
* 逐模型族归约之后再删除时，所有 runner-up 都已被丢弃；排除某个模型族的领头项，就会移除整个模型族，
  而不是回退到该族表现最佳的剩余运行。

没有排除项时，这两种写法看起来都正确，但都会导致同一种失败：调用方按名称查找模型族时，
如果该族只是缺席，就会触发 `KeyError`。这些测试会在磁盘上构建 registry，而不对 loader 打补丁，
因为第一种情况由 SQL 决定，给 loader 打补丁无法验证它。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import analytics

_SCHEMA = """
CREATE TABLE training_runs (
    training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT
);
CREATE TABLE prediction_sets (
    prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT, checkpoint_value INTEGER
);
CREATE TABLE prediction_metrics (
    prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_mean_daily REAL, ic_std REAL,
    ic_n_days INTEGER
);
CREATE TABLE fold_metrics (prediction_hash TEXT, fold INTEGER, ic REAL);
"""

# (prediction_hash, family, config_name, ic, ic_n_days)
_ROWS = [
    ("lin_hi", "linear", "ridge_hi", 0.05, 1000),
    ("lin_lo", "linear", "ridge_lo", 0.04, 1000),
    ("gbm_hi", "gbm", "leaves_hi", 0.08, 1000),
    ("gbm_lo", "gbm", "leaves_lo", 0.06, 1000),
]


def _write(db_path: Path, rows: list[tuple]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as db:
        db.executescript(_SCHEMA)
        for phash, family, config, ic, n_days in rows:
            db.execute(
                "INSERT INTO training_runs VALUES (?, ?, ?, ?)",
                (f"t_{phash}", family, config, "fwd_ret_21d"),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', NULL)",
                (phash, f"t_{phash}"),
            )
            db.execute(
                "INSERT INTO prediction_metrics VALUES (?, ?, ?, 0.1, ?)",
                (phash, ic, ic, n_days),
            )
            db.execute("INSERT INTO fold_metrics VALUES (?, 0, ?)", (phash, ic))


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """用 ``rows`` 构建 etfs registry，并让 loader 指向它。"""

    def build(rows: list[tuple] = _ROWS) -> None:
        _write(tmp_path / "etfs" / "run_log" / "registry.db", rows)
        monkeypatch.setattr(
            analytics, "registry_path", lambda cs: tmp_path / cs / "run_log" / "registry.db"
        )
        monkeypatch.setitem(analytics.PRIMARY_LABELS, "etfs", "fwd_ret_21d")

    return build


def _leaders(**kwargs) -> dict[str, str]:
    result = analytics.load_best_ic_per_family(["linear", "gbm"], case_studies=["etfs"], **kwargs)
    if result.is_empty():
        return {}
    return dict(zip(result["family"], result["config_name"], strict=True))


def test_without_an_exclusion_each_family_reports_its_leader(registry) -> None:
    registry()
    assert _leaders() == {"linear": "ridge_hi", "gbm": "leaves_hi"}


def test_excluding_a_leader_falls_back_to_the_family_runner_up(registry) -> None:
    registry()
    # 如果只筛选返回的 frame，两个模型族都不会留下。
    assert _leaders(exclude_prediction_hashes=["lin_hi", "gbm_hi"]) == {
        "linear": "ridge_lo",
        "gbm": "leaves_lo",
    }


def test_an_excluded_row_does_not_set_the_coverage_bar(registry) -> None:
    """查询后再筛选无法处理的情况。

    `lin_hi` 的评分天数多于同族其他结果，因此只有它能越过覆盖率门槛。排除它之后，门槛必须降到剩余 linear 行所达到的水平；
    如果等查询结果返回后再排除，就会因为覆盖率门槛已提前移除 `linear` 的 `lin_lo`，导致该族没有结果。
    """
    registry(
        [
            ("lin_hi", "linear", "ridge_hi", 0.05, 1200),
            ("lin_lo", "linear", "ridge_lo", 0.04, 1000),
            ("gbm_hi", "gbm", "leaves_hi", 0.08, 1000),
        ]
    )
    assert _leaders() == {"linear": "ridge_hi", "gbm": "leaves_hi"}
    assert _leaders(exclude_prediction_hashes=["lin_hi"]) == {
        "linear": "ridge_lo",
        "gbm": "leaves_hi",
    }


def test_the_bar_is_recomputed_per_family_not_globally(registry) -> None:
    """排除某个模型族的高覆盖率行，不得改变其他模型族的门槛。"""
    registry(
        [
            ("lin_hi", "linear", "ridge_hi", 0.05, 1200),
            ("lin_lo", "linear", "ridge_lo", 0.04, 1000),
            ("gbm_hi", "gbm", "leaves_hi", 0.08, 1000),
            ("gbm_lo", "gbm", "leaves_lo", 0.06, 900),
        ]
    )
    result = _leaders(exclude_prediction_hashes=["lin_hi"])
    # gbm_lo 仍低于 gbm 自身的 1000 门槛，因此必须继续排除。
    assert result == {"linear": "ridge_lo", "gbm": "leaves_hi"}


def test_excluding_every_row_of_one_family_drops_only_that_family(registry) -> None:
    registry()
    assert _leaders(exclude_prediction_hashes=["lin_hi", "lin_lo"]) == {"gbm": "leaves_hi"}


def test_excluding_everything_returns_an_empty_frame(registry) -> None:
    registry()
    assert _leaders(exclude_prediction_hashes=["lin_hi", "lin_lo", "gbm_hi", "gbm_lo"]) == {}


def test_an_empty_exclusion_is_not_read_as_no_filter(registry) -> None:
    # `[]` 是 falsy；若实现按真假值分支，而不是检查 `is None`，就会跳过此处的筛选，
    # 虽然结果正确，路径却错误。固定这一测试可防止今后改为非空默认值时问题悄然通过。
    registry()
    assert _leaders(exclude_prediction_hashes=[]) == {"linear": "ridge_hi", "gbm": "leaves_hi"}
