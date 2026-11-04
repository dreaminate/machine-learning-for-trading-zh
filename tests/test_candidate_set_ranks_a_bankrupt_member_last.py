"""canonical 验证排名应将破产成员排在末位，而不是拒绝整个集合。

ml4t/agent-workspace#1079，canonical 部分。preview 部分中的 `rank_by_validation_sharpe` 位于
`cme_futures/research_workflow.py`，由提交 f84b0ec0 修复；
两者使用同一规则，必须保持一致。

这里的拒绝并非由某个筛选器删除行导致。`sharpe.is_not_null()` 会移除该成员，随后 height 检查发现剩余行数少于集合成员数，
于是拒绝整个集合。因此破产成员必须先通过筛选才能参与排名；仅添加排序键不会改变任何结果。
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
import pytest

from case_studies.research import comparison
from case_studies.research.comparison import CandidateSet


@dataclass(frozen=True)
class _Opened:
    complete: bool = True


class _Backtests:
    def __init__(self, table: pl.DataFrame) -> None:
        self._table = table

    def table(self, **_: object) -> pl.DataFrame:
        return self._table


class _Study:
    def __init__(self, table: pl.DataFrame) -> None:
        self.backtests = _Backtests(table)


def _table(rows, *, with_ruin: bool = True) -> pl.DataFrame:
    data = {
        "backtest_hash": [r[0] for r in rows],
        "sharpe": [r[1] for r in rows],
        "split": ["validation"] * len(rows),
        "execution_tier": ["canonical"] * len(rows),
        "stage": ["signal"] * len(rows),
    }
    if with_ruin:
        data["ruin"] = [r[2] for r in rows]
    return pl.DataFrame(data, schema_overrides={"sharpe": pl.Float64, "ruin": pl.Float64})


def _rank(monkeypatch, rows, members, *, with_ruin: bool = True) -> list[str]:
    monkeypatch.setattr(
        comparison, "Result", type("R", (), {"open": staticmethod(lambda *_: _Opened())})
    )
    candidate_set = CandidateSet(
        study=_Study(_table(rows, with_ruin=with_ruin)),
        hash="set1",
        name="cohort",
        member_kind="backtest",
        members=tuple(members),
        comparison_contract={},
    )
    return list(candidate_set._ranked_validation_hashes())


def test_a_bankrupt_member_ranks_last_rather_than_rejecting_the_set(monkeypatch) -> None:
    """十一名偿付能力正常的成员和一名破产成员，共构成十二个结果的排名。"""
    rows = [("solid", 1.2, 0.0), ("broke", None, 1.0), ("better", 2.0, 0.0)]
    assert _rank(monkeypatch, rows, ["solid", "broke", "better"]) == ["better", "solid", "broke"]


def test_the_bankrupt_member_is_never_the_best(monkeypatch) -> None:
    """`best_validation_sharpe` 会取首项，因此将破产成员排在末位就是保护措施。"""
    rows = [("broke", None, 1.0), ("thin", -0.4, 0.0)]
    assert _rank(monkeypatch, rows, ["broke", "thin"])[0] == "thin"


def test_bankrupt_members_break_their_tie_on_identity(monkeypatch) -> None:
    """基于相同原因，破产成员也采用与可排名成员相同的平局处理规则。"""
    rows = [("b", None, 1.0), ("a", None, 1.0), ("live", 0.1, 0.0)]
    assert _rank(monkeypatch, rows, ["b", "a", "live"]) == ["live", "a", "b"]


def test_a_null_sharpe_without_the_flag_still_rejects_the_set(monkeypatch) -> None:
    """这是 Sharpe 为空的另一种原因，但该成员仍不具备资格。"""
    rows = [("measured", 0.5, 0.0), ("unmeasured", None, 0.0)]
    with pytest.raises(ValueError, match="ineligible selection member"):
        _rank(monkeypatch, rows, ["measured", "unmeasured"])


def test_a_registry_written_before_the_ruin_column_keeps_the_old_rule(monkeypatch) -> None:
    """缺少该列不等于没有破产成员；在这种情况下，空值只表示一种含义。"""
    rows = [("measured", 0.5, None), ("unmeasured", None, None)]
    with pytest.raises(ValueError, match="ineligible selection member"):
        _rank(monkeypatch, rows, ["measured", "unmeasured"], with_ruin=False)


def test_an_all_solvent_set_ranks_exactly_as_before(monkeypatch) -> None:
    """常见情形的结果不得改变。"""
    rows = [("mid", 1.0, 0.0), ("top", 3.0, 0.0), ("low", -1.0, 0.0)]
    assert _rank(monkeypatch, rows, ["mid", "top", "low"]) == ["top", "mid", "low"]


def test_a_set_whose_members_all_went_bankrupt_has_nothing_to_select(monkeypatch) -> None:
    """只有在前面仍有偿付能力正常的成员时，排在末位才足以保护选择结果。

    `best_validation_sharpe` 无条件选取首项，因此全员破产的集合仍会返回破产成员；这正是 #920 试图避免的结果，也是此处修复所覆盖的情况。
    """
    rows = [("a", None, 1.0), ("b", None, 1.0)]
    with pytest.raises(ValueError, match="no solvent member to select"):
        _rank(monkeypatch, rows, ["a", "b"])
