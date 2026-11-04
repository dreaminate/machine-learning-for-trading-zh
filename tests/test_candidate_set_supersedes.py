"""声明的候选集代次是否可以传给 `CandidateSet.create`。

notebook 发布 candidate set 并更改成员后，必须注明被替代的 generation，否则 `create` 会拒绝写入。它引用的 hash 来自已提交源码，
因此同一声明会覆盖 notebook 无法区分的三种情况；在已发布仓库最重要的场景中，无条件提供该 hash 是错误的——读者的干净 clone 中，
`run_log/` 被 git 忽略，且没有可 supersede 的 generation。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.research import CandidateSet, candidate_set_supersedes
from case_studies.research.workspace import Study


@pytest.fixture
def study(tmp_path: Path) -> Study:
    case_dir = tmp_path / "cs"
    (case_dir / "run_log").mkdir(parents=True)
    return Study(
        case_study="cs",
        root=case_dir,
        release_root=tmp_path,
        output_root=tmp_path,
        read_only=False,
        entry_point="test",
        manifest={},
    )


def _generations(study: Study, rows: list[tuple[str, str | None]]) -> None:
    """直接写入 lineage，让测试明确 registry 的内容，而非通过构建过程生成。"""
    db = sqlite3.connect(study.root / "run_log" / "registry.db")
    db.execute(
        "CREATE TABLE IF NOT EXISTS candidate_sets ("
        "set_hash TEXT PRIMARY KEY, name TEXT, member_kind TEXT, comparison_contract_json TEXT, "
        "created_at TEXT, git_commit TEXT, supersedes_hash TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS candidate_set_members "
        "(set_hash TEXT, member_hash TEXT, ordinal INTEGER)"
    )
    for index, (set_hash, supersedes) in enumerate(rows):
        db.execute(
            "INSERT INTO candidate_sets VALUES (?,?,?,?,?,?,?)",
            (
                set_hash,
                "the-set",
                "backtest",
                '{"protocol": {}}',
                f"2026-01-0{index + 1}",
                "abc",
                supersedes,
            ),
        )
        db.execute("INSERT INTO candidate_set_members VALUES (?, ?, 0)", (set_hash, "member"))
    db.commit()
    db.close()


def test_a_clean_clone_withholds_the_declaration(study: Study) -> None:
    """完全没有 `candidate_sets` 表，这正是读者初始拿到的状态。

    `create` 会拒绝声称要 supersede 其他代次的首个 generation，因此 notebook 若在此处提供已提交的 hash，读者第一次运行时就会失败。
    """
    assert not (study.root / "run_log" / "registry.db").exists()

    assert candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") is None


def test_an_empty_lineage_withholds_the_declaration(study: Study) -> None:
    """该表存在，但没有此名称对应的任何 generation。"""
    _generations(study, [])

    assert candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") is None


def test_the_re_run_offers_the_hash_its_own_generation_replaced(study: Study) -> None:
    """当前生效的 generation 正是此声明所生成的那一代。"""
    _generations(study, [("aaaaaaaaaaaa", None), ("bbbbbbbbbbbb", "aaaaaaaaaaaa")])

    assert (
        candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") == "aaaaaaaaaaaa"
    )


def test_the_refit_offers_a_hash_that_names_the_tip(study: Study) -> None:
    """该声明指向当前 head，因此下一代会 supersede 它。"""
    _generations(study, [("aaaaaaaaaaaa", None)])

    assert (
        candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") == "aaaaaaaaaaaa"
    )


def test_a_hash_naming_neither_the_tip_nor_its_predecessor_is_withheld(study: Study) -> None:
    """随后 `create` 会拒绝操作，并指出它要求的 hash，这比猜测更可靠。"""
    _generations(study, [("aaaaaaaaaaaa", None), ("bbbbbbbbbbbb", "aaaaaaaaaaaa")])

    assert candidate_set_supersedes(study, name="the-set", declared="cccccccccccc") is None


def test_no_declaration_is_no_declaration(study: Study) -> None:
    _generations(study, [("aaaaaaaaaaaa", None)])

    assert candidate_set_supersedes(study, name="the-set", declared=None) is None
    assert candidate_set_supersedes(study, name="the-set", declared="") is None


def test_the_resolver_is_exported_beside_create() -> None:
    """这是 `CandidateSet.create` 自身的 `supersedes` 参数需要做出的判断。"""
    assert "supersedes" in CandidateSet.create.__code__.co_varnames
    assert pl is not None
