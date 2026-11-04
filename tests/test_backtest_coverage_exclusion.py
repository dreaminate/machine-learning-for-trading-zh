"""仅覆盖横截面部分样本的预测集会从候选池中剔除。

选择逻辑已经会拒绝一类无法排名的结果：`degenerate_prediction_sql` 会剔除某个 fold 中所有系数都降为零的预测集，因为基于剩余 folds 汇总得到的 IC 不代表模型结果。只给三分之二的 symbol 打分也属于同类情况：它会与覆盖整个 universe 的模型族竞争，排行榜最终比较的是两种不同的实验。

覆盖率的分母按特征面板提供的内容计算，因此，某个模型族若完整交付了分配给它的数据，就不会因继承而来的缺口被拒绝。下面两个 fixture 的区别就在于此。

这些测试过去会检查 `load_backtest_predictions`：它在加载时应用同一规则，但仓库中没有任何调用方，因此测试只证明了一段从未运行过的代码的性质。现在它们检查 `undercovered_prediction_members`；`prediction_members_in_force` 会调用该函数来构建候选池。
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.notebook_contracts import undercovered_prediction_members

LABEL = "fwd_ret_1d"
FOLDS = [{"fold": 0, "val_start": dt.date(2020, 1, 6), "val_end": dt.date(2020, 1, 17)}]
SESSIONS = [dt.datetime(2020, 1, d, 16, 0) for d in (6, 7, 8, 9, 10, 13, 14, 15, 16, 17)]
UNIVERSE = ("AAA", "BBB", "CCC")


def _write_predictions(case_dir: Path, phash: str, symbols) -> None:
    out = case_dir / "run_log" / "predictions" / phash
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, "fold_id": 0, "y_score": 0.5, "y_true": 0.01}
            for ts in SESSIONS
            for sym in symbols
        ]
    ).write_parquet(out / "predictions.parquet")


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    labels = tmp_path / "labels"
    labels.mkdir(parents=True)
    pl.DataFrame(
        [{"timestamp": ts, "symbol": sym, LABEL: 0.01} for ts in SESSIONS for sym in UNIVERSE]
    ).write_parquet(labels / f"{LABEL}.parquet")

    db_path = tmp_path / "run_log" / "registry.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.executescript(
        """
        CREATE TABLE training_runs (training_hash TEXT, family TEXT, label TEXT,
                                    config_name TEXT, created_at TEXT, spec_json TEXT);
        CREATE TABLE prediction_sets (prediction_hash TEXT, training_hash TEXT, split TEXT);
        CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
        """
    )
    for phash, family, symbols in (
        ("whole", "gbm", UNIVERSE),
        ("narrow", "deep_learning", ("AAA", "BBB")),
    ):
        db.execute(
            "INSERT INTO training_runs VALUES (?,?,?,?,?,?)",
            (f"t-{phash}", family, LABEL, "default", "2026-01-01", None),
        )
        db.execute(
            "INSERT INTO prediction_sets VALUES (?,?,?)", (phash, f"t-{phash}", "validation")
        )
        _write_predictions(tmp_path, phash, symbols)
    db.commit()
    db.close()
    return tmp_path


@pytest.fixture
def wide_panel(case_dir: Path) -> Path:
    """覆盖整个 universe 的特征，因此范围较窄的结果丢失了分配给它的行。"""
    features = case_dir / "features"
    features.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [{"timestamp": ts, "symbol": sym, "x": 1.0} for ts in SESSIONS for sym in UNIVERSE]
    ).write_parquet(features / "financial.parquet")
    return case_dir


@pytest.fixture(autouse=True)
def declared(monkeypatch):
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "fold_boundaries", lambda cs, label: list(FOLDS))
    monkeypatch.setattr(cv_window, "_holdout_window", lambda cs: None)


def _short(case_dir: Path, minimum: float | None = 0.98) -> dict[str, str]:
    return undercovered_prediction_members(
        case_dir, ["whole", "narrow"], case_study="cs", minimum=minimum
    )


def test_the_narrow_set_is_reported_and_the_whole_one_is_not(wide_panel):
    assert sorted(_short(wide_panel)) == ["narrow"]


def test_the_reason_names_the_entity_that_was_never_scored(wide_panel):
    reason = _short(wide_panel)["narrow"]
    assert "CCC" in reason
    assert "never scored" in reason


def test_a_shortfall_the_feature_panel_caused_withholds_nothing(case_dir):
    """仍是相同的两个预测集，但面板始终只提供 AAA 和 BBB。

    此时，`deep_learning` 已完整覆盖分配给它的样本，而 `gbm` 的第三个 symbol 属于额外数据；因此，若门槛按标签面板计量，就会拒绝错误的结果。
    """
    features = case_dir / "features"
    features.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [{"timestamp": ts, "symbol": sym, "x": 1.0} for ts in SESSIONS for sym in ("AAA", "BBB")]
    ).write_parquet(features / "financial.parquet")

    assert _short(case_dir) == {}


def test_a_set_whose_coverage_cannot_be_evaluated_is_withheld_not_admitted(wide_panel):
    """检查无法运行时不得被视为通过，这是本模块自身的规则。"""
    bad = wide_panel / "run_log" / "predictions" / "narrow" / "predictions.parquet"
    pl.read_parquet(bad).drop("y_score").write_parquet(bad)

    short = _short(wide_panel)
    assert sorted(short) == ["narrow"]
    assert "could not be evaluated" in short["narrow"]


def test_a_key_only_the_financial_panel_offers_is_still_achievable(case_dir):
    """分母使用 financial 面板，因为连接操作会保留这一侧。

    `load_modeling_dataset` 会将 model-based 面板 LEFT-join 到 financial 面板上
    （见 `utils/modeling.py:969` 和 `:987`），然后才与标签做 inner-join。因此，存在于 `financial`、缺失于 `model_based` 的键仍会进入设计矩阵，而 model-based 列中对应的值为空。每个模型族都有缺失值处理策略：gbm 会原样传递，linear 使用中位数填充，序列模型族使用均值填充。因此，这一行会交给模型，而不是被删除；若某个模型族从未为它打分，就等于丢失了分配给它的键。

    如果改为取两个面板的交集，该键就会变得不可达，并使该模型族看起来覆盖完整。这里的 `CCC` 正是这个键：`deep_learning` 从未为它打分，覆盖率因此只有 66.7%。
    """
    features = case_dir / "features"
    features.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [{"timestamp": ts, "symbol": sym, "x": 1.0} for ts in SESSIONS for sym in UNIVERSE]
    ).write_parquet(features / "financial.parquet")
    pl.DataFrame(
        [{"timestamp": ts, "symbol": sym, "z": 1.0} for ts in SESSIONS for sym in ("AAA", "BBB")]
    ).write_parquet(features / "model_based.parquet")

    short = _short(case_dir)
    assert sorted(short) == ["narrow"]
    assert "CCC" in short["narrow"]


def test_a_model_based_panel_narrower_than_financial_does_not_shrink_the_denominator(case_dir):
    """对同一 fixture 做计量，而不是执行排除。

    将计数与排除结果分别固定，才能说明上一项测试采用了哪条规则：按面板交集计算的分母包含 2 个实体，按 financial 面板计算的分母包含 3 个；只有后一种会把 `deep_learning` 未覆盖的 `CCC` 计入缺失。
    """
    from case_studies.utils.coverage import feature_panel_keys

    features = case_dir / "features"
    features.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [{"timestamp": ts, "symbol": sym, "x": 1.0} for ts in SESSIONS for sym in UNIVERSE]
    ).write_parquet(features / "financial.parquet")
    pl.DataFrame(
        [{"timestamp": ts, "symbol": sym, "z": 1.0} for ts in SESSIONS for sym in ("AAA", "BBB")]
    ).write_parquet(features / "model_based.parquet")

    panel = feature_panel_keys(case_dir)
    assert panel is not None
    assert sorted(panel.get_column("entity").unique().to_list()) == sorted(UNIVERSE)
