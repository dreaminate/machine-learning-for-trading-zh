"""一个 generation 若已被其发布名称中的后续版本取代，就属于已退役版本。

使用修正后的输入制品重新拟合，会产生新的预测身份，并发布一个替代前一版本的快照。已退役的行仍保留在
``training_runs`` 和 ``prediction_sets`` 中，因为被替代记录本身就是证据；只有 ``official_populations`` 能说明哪个 generation 当前有效。
因此，直接联接结果表的读者会看到两行，而 study 只对应一行；仅看数值无法区分它们，因为只改变声明输入的重新拟合会让所有指标逐位相同。

问题必须按名称逐一判断。同一个 prediction identity 可以合理地列在多个名称下——模型族自己的 population、后续阶段冻结的案例级 population、
缩减运行自己的快照——而这些快照的冻结时间不同，因此某个快照可能继续列出其发布者已经替换的 generation。若按并集来判断退役状态，
这个 generation 仍可参与排名；2026-10-16 在 fx_pairs 测得了这一缺陷：fx_pairs 的第 12 章 TabM 单元格使用的是已退役拟合结果。
"""

import json
import sqlite3

import pytest

from case_studies.research.population import retired_prediction_hashes

FAMILY = "fx_pairs:fwd_ret_1d+fwd_ret_5d+fwd_ret_21d:tabular_dl"
CASE_WIDE = "fx_pairs:validation-predictions"


def _registry(rows):
    """创建一个内存注册表，每个输入条目对应一行 official_populations。

    ``name`` 是真实 schema 的一部分，也是待回答问题的一部分；缺少它的夹具无法构造出流水线实际可能产生的结构。
    """
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE official_populations (population_hash TEXT, name TEXT NOT NULL, "
        "supersedes_hash TEXT, member_kind TEXT, snapshot_json TEXT)"
    )
    for population_hash, name, supersedes, kind, members in rows:
        db.execute(
            "INSERT INTO official_populations VALUES (?, ?, ?, ?, ?)",
            (population_hash, name, supersedes, kind, json.dumps({"members": list(members)})),
        )
    return db


def test_a_registry_with_no_populations_table_retires_nothing():
    # 全新克隆中 run_log/ 被 gitignore 忽略，因此读者起步时根本没有该表。
    db = sqlite3.connect(":memory:")
    assert retired_prediction_hashes(db) == set()


def test_a_single_generation_retires_nothing():
    db = _registry([("gen1", FAMILY, None, "prediction", ["a", "b"])])
    assert retired_prediction_hashes(db) == set()


def test_a_superseded_generations_members_are_retired():
    db = _registry(
        [
            ("gen1", FAMILY, None, "prediction", ["old_a", "old_b"]),
            ("gen2", FAMILY, "gen1", "prediction", ["new_a", "new_b"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"old_a", "old_b"}


def test_a_member_carried_into_the_new_generation_is_not_retired():
    # 重新拟合会移动部分身份并保留其他身份；无论旧快照如何记录，新快照仍包含的身份都处于有效状态。
    db = _registry(
        [
            ("gen1", FAMILY, None, "prediction", ["kept", "moved_old"]),
            ("gen2", FAMILY, "gen1", "prediction", ["kept", "moved_new"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"moved_old"}


def test_a_hash_in_no_population_is_not_retired():
    # 没有声明任何版本取代它；注册表也可能包含 study 从未按名称发布过的结果。
    db = _registry([("gen1", FAMILY, None, "prediction", ["published"])])
    assert "unpublished" not in retired_prediction_hashes(db)


def test_a_three_generation_chain_retires_all_but_the_tip():
    db = _registry(
        [
            ("gen1", FAMILY, None, "prediction", ["a1"]),
            ("gen2", FAMILY, "gen1", "prediction", ["a2"]),
            ("gen3", FAMILY, "gen2", "prediction", ["a3"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"a1", "a2"}


def test_backtest_populations_do_not_retire_prediction_hashes():
    # 不同 member kind 共用一张表和一套名称空间；已退役的 backtest 快照不能说明 prediction identity 的状态。
    db = _registry(
        [
            ("bt1", "fx_pairs:backtests", None, "backtest", ["shared"]),
            ("bt2", "fx_pairs:backtests", "bt1", "backtest", ["other"]),
            ("pred1", FAMILY, None, "prediction", ["shared"]),
        ]
    )
    assert retired_prediction_hashes(db) == set()


def test_two_independent_current_generations_both_stay_live():
    # 两个名称各有自己的链：一个名称下的替代关系不能退役另一个名称下的成员。
    db = _registry(
        [
            ("a1", FAMILY, None, "prediction", ["a_old"]),
            ("a2", FAMILY, "a1", "prediction", ["a_new"]),
            ("b1", CASE_WIDE, None, "prediction", ["b_only"]),
        ]
    )
    retired = retired_prediction_hashes(db)
    assert retired == {"a_old"}
    assert "b_only" not in retired


def test_a_live_snapshot_under_another_name_does_not_un_retire_a_refit():
    """这是 fx_pairs 中的情况，也是全局形式判断错误的案例。

    ``08_tabular_dl`` 会发布模型族自己的 population，并在重新拟合后推进它。``13_backtest`` 会发布覆盖所有模型族预测的案例级 population，
    上次运行是在 9 月；因此它的有效快照仍会把已被取代的 TabM generation 与其他模型族的有效集合并列。退役这些成员的是重新拟合；
    无人重跑的快照不能让它们继续有效。
    """
    db = _registry(
        [
            ("fam1", FAMILY, None, "prediction", ["tabm_old_1", "tabm_old_2"]),
            ("fam2", FAMILY, "fam1", "prediction", ["tabm_new_1", "tabm_new_2"]),
            ("wide1", CASE_WIDE, None, "prediction", ["tabm_old_1", "tabm_old_2", "gbm_live"]),
        ]
    )
    retired = retired_prediction_hashes(db)
    assert retired == {"tabm_old_1", "tabm_old_2"}
    # 同一旧快照中其他模型族的成员不受影响：没有任何名称中的后续版本取代它们。
    assert "gbm_live" not in retired


def test_a_case_wide_snapshot_that_was_re_run_carries_the_new_generation():
    """crypto 中的情况；同一规则必须保留该状态。

    在该案例中，模型族笔记本也会推进案例级 population，因此两个名称都指向新 generation，只有旧版本退役。此修复不能将下游阶段的重跑
    本身变成退役状态的来源。
    """
    db = _registry(
        [
            ("fam1", FAMILY, None, "prediction", ["tabm_old"]),
            ("fam2", FAMILY, "fam1", "prediction", ["tabm_new"]),
            ("wide1", CASE_WIDE, None, "prediction", ["tabm_old", "gbm_live"]),
            ("wide2", CASE_WIDE, "wide1", "prediction", ["tabm_new", "gbm_live"]),
        ]
    )
    assert retired_prediction_hashes(db) == {"tabm_old"}


def test_a_lineage_the_reduction_cannot_read_raises_rather_than_retiring_nothing():
    """无法读取沿袭关系与沿袭为空，是两种不同答案。

    捕获所有 ``OperationalError`` 会把 schema 不匹配解释为“尚未发布任何内容”；这是所有读者最难发现的情况：它会同时为两个 generation
    排名，且不报告错误。缺表情况应通过 ``sqlite_master`` 判断，只有确实没有表时才返回空集合。
    """
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE official_populations (population_hash TEXT, supersedes_hash TEXT, "
        "member_kind TEXT, snapshot_json TEXT)"
    )
    db.execute(
        "INSERT INTO official_populations VALUES (?, ?, ?, ?)",
        ("gen1", None, "prediction", json.dumps({"members": ["a"]})),
    )
    with pytest.raises(sqlite3.OperationalError):
        retired_prediction_hashes(db)
