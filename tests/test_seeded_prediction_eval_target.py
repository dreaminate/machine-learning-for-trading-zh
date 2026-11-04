"""seed 生成的分类 prediction set 必须带有连续值 eval_actual。

canonical 注册表遵循一项 CI 夹具也必须复现的不变量：当且仅当训练运行使用的 label 出现在该案例研究 ``setup.yaml`` 的
``labels.classification_eval_label`` 声明中时，prediction artifact 才带有 ``eval_actual``。对全部九个案例研究进行测量，
在 5,290 个 linear artifact 中，每个使用已声明 label 的 artifact 都有该列，其他 artifact 则都没有。

这一点很重要，因为夹具中的注册表行都是真实数据。分类 prediction set 会携带生产流程计算的 ``ic_mean_daily``，而生产流程只会根据连续收益
计算该值。因此，缺少此列的 artifact 与自己的注册表行相矛盾；``11_ml_pipeline/07_case_study_insights`` 会因此拒绝整本笔记本，
而不是将分数与二元标签相关联——后者衡量的是类别区分度，而非相对于实际收益的排序。

这些测试固定了该列允许使用的数据来源；这正是容易悄然出错的部分：必须是连续目标值，不能是类别列。
"""

import sqlite3

import polars as pl
import pytest

from tests.fixtures import seed_results

# 使用两个案例研究，因为 seeder 有两条路径。自身没有 artifact 的组会使用伪造网格，这正是下方 crypto 夹具的情况；
# 有 artifact 的组则提供 panel，供同组其余数据 seed 到其上。
REWRITTEN_CS = "crypto_perps_funding"
REWRITTEN_CLS_LABEL = "fwd_dir_8h"
CASE_STUDY = "sp500_equity_option_analytics"
CLASSIFICATION_LABEL = "fwd_dir_5d"
REGRESSION_LABEL = "fwd_ret_5d"


def _registry(cs_dir, rows):
    """构造最小注册表，每行包含一条训练运行和一个 prediction set。"""
    db = cs_dir / "run_log" / "registry.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE training_runs (training_hash TEXT, label TEXT, family TEXT)")
    con.execute(
        "CREATE TABLE prediction_sets (prediction_hash TEXT, training_hash TEXT, split TEXT)"
    )
    for p_hash, label in rows:
        con.execute("INSERT INTO training_runs VALUES (?, ?, 'linear')", (f"t_{p_hash}", label))
        con.execute(
            "INSERT INTO prediction_sets VALUES (?, ?, 'validation')", (p_hash, f"t_{p_hash}")
        )
    con.commit()
    con.close()


def _write_artifact(cs_dir, p_hash, frame):
    path = cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def _read(cs_dir, p_hash):
    return pl.read_parquet(cs_dir / "run_log" / "predictions" / p_hash / "predictions.parquet")


def _panel(n_dates=8, n_symbols=4, *, actual, eval_actual=None):
    """构造结构接近真实 artifact、键值也接近真实场景的参考数据。"""
    import datetime as dt

    dates = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(n_dates)]
    rows = {
        "symbol": [f"S{j}" for _ in dates for j in range(n_symbols)],
        "timestamp": [d for d in dates for _ in range(n_symbols)],
        "fold": [i // 4 % 2 for i in range(n_dates) for _ in range(n_symbols)],
        "actual": actual * (n_dates * n_symbols // len(actual)),
        "prediction": [0.001 * i for i in range(n_dates * n_symbols)],
    }
    frame = pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Date))
    if eval_actual is not None:
        frame = frame.with_columns(
            pl.Series("eval_actual", eval_actual * (n_dates * n_symbols // len(eval_actual)))
        )
    return frame


@pytest.fixture
def cs_dir(tmp_path):
    return tmp_path / CASE_STUDY


@pytest.fixture
def rewritten_cs_dir(tmp_path):
    return tmp_path / REWRITTEN_CS


def test_a_fabricated_classification_set_gets_a_continuous_eval_target(rewritten_cs_dir):
    _registry(rewritten_cs_dir, [("aaaa", REWRITTEN_CLS_LABEL)])
    seed_results._backfill_all_prediction_parquets(rewritten_cs_dir, REWRITTEN_CS)

    frame = _read(rewritten_cs_dir, "aaaa")
    assert "eval_actual" in frame.columns
    # 使用连续值，而非类别编码。与二值列计算秩相关，衡量的是分数区分类别的能力，类似 AUC；它不是 IC 所表示的、相对于实际收益的排序。
    assert frame["eval_actual"].n_unique() > 2


def test_a_reference_artifacts_own_eval_target_survives_seeding(cs_dir):
    # 'keeper' 是 seeder 保留的真实 artifact，并为同一 (split, label) 组中所有其他 seed 数据提供 panel。
    _registry(cs_dir, [("keeper", CLASSIFICATION_LABEL), ("seeded", CLASSIFICATION_LABEL)])
    _write_artifact(
        cs_dir,
        "keeper",
        _panel(actual=[0.0, 1.0, 1.0, 0.0], eval_actual=[-0.02, 0.03, 0.01, -0.04]),
    )
    seed_results._backfill_all_prediction_parquets(cs_dir, CASE_STUDY)

    seeded = _read(cs_dir, "seeded")
    reference = _read(cs_dir, "keeper")
    assert "eval_actual" in seeded.columns
    # 必须按键逐行比较，而非只检查集合包含关系：若列顺序被打乱，或列值恒定但取自相同集合，包含关系仍会通过；但此时每个分数都会与
    # 错误的实际收益配对。这正是此测试要捕获的问题。
    joined = seeded.join(
        reference.select("symbol", "timestamp", "eval_actual"),
        on=["symbol", "timestamp"],
        how="inner",
        suffix="_reference",
    )
    assert joined.height == seeded.height
    assert joined["eval_actual"].to_list() == joined["eval_actual_reference"].to_list()


def test_a_class_valued_actual_is_never_reused_as_the_eval_target(cs_dir):
    # reference 是没有自身 eval_actual 的分类 artifact，因此其中的 `actual` 是类别标签。若将其用作别名，就会把二元目标放在应由连续收益
    # 占据的位置。
    _registry(cs_dir, [("keeper", CLASSIFICATION_LABEL), ("seeded", CLASSIFICATION_LABEL)])
    _write_artifact(cs_dir, "keeper", _panel(actual=[0.0, 1.0, 1.0, 0.0]))
    seed_results._backfill_all_prediction_parquets(cs_dir, CASE_STUDY)

    seeded = _read(cs_dir, "seeded")
    assert "eval_actual" in seeded.columns
    assert set(seeded["eval_actual"].to_list()) != {0.0, 1.0}
    assert seeded["eval_actual"].n_unique() > 2


def test_every_set_of_one_group_agrees_on_the_realized_return(rewritten_cs_dir):
    _registry(
        rewritten_cs_dir,
        [("one", REWRITTEN_CLS_LABEL), ("two", REWRITTEN_CLS_LABEL)],
    )
    seed_results._backfill_all_prediction_parquets(rewritten_cs_dir, REWRITTEN_CS)

    one, two = _read(rewritten_cs_dir, "one"), _read(rewritten_cs_dir, "two")
    joined = one.join(two, on=["symbol", "timestamp"], how="inner", suffix="_two")
    assert joined.height == one.height
    assert joined["eval_actual"].to_list() == joined["eval_actual_two"].to_list()


def test_a_regression_set_carries_no_eval_target(cs_dir):
    # 对回归 label，生产流程从不写入此列；即使该 set 所 seed 到的 panel 是带有 eval_actual 的分类 artifact，也不会写入。
    _registry(cs_dir, [("keeper", REGRESSION_LABEL), ("seeded", REGRESSION_LABEL)])
    _write_artifact(
        cs_dir,
        "keeper",
        _panel(actual=[-0.01, 0.02, 0.03, -0.02], eval_actual=[-0.02, 0.03, 0.01, -0.04]),
    )
    seed_results._backfill_all_prediction_parquets(cs_dir, CASE_STUDY)

    assert "eval_actual" not in _read(cs_dir, "seeded").columns
