"""破产回测排在末位；未测量的回测仍会使排名被拒绝。

ml4t/agent-workspace#1079。对于资金权益降至零的路径，破产止损（#920）会有意将 `sharpe` 登记为空值，因为破产路径不应产生可排名的 Sharpe。`rank_by_validation_sharpe` 此前会将空 Sharpe 视为“未测量”并拒绝整个排名；因此，若扫描中有一个破产成员和多个有偿付能力的成员，就会导致所有成员都无法排名。CI 运行 34157373964 中观察到该问题：#1003 允许扫描登记真实交易回测后，cme_futures 的 14_portfolio_management、15_risk_management、16_costs 和 19_strategy_analysis 都因此失败。
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
import pytest

from case_studies.cme_futures.research_workflow import rank_by_validation_sharpe


@dataclass(frozen=True)
class _Result:
    hash: str


class _Backtests:
    def __init__(self, table: pl.DataFrame) -> None:
        self._table = table

    def table(self, *, include_preview: bool = False) -> pl.DataFrame:
        return self._table


class _Study:
    def __init__(self, table: pl.DataFrame) -> None:
        self.backtests = _Backtests(table)


def _table(rows: list[tuple[str, float | None, float | None]], *, with_ruin: bool = True):
    data = {
        "backtest_hash": [r[0] for r in rows],
        "sharpe": [r[1] for r in rows],
    }
    if with_ruin:
        data["ruin"] = [r[2] for r in rows]
    return pl.DataFrame(data, schema_overrides={"sharpe": pl.Float64, "ruin": pl.Float64})


def _rank(rows, hashes, *, with_ruin=True):
    study = _Study(_table(rows, with_ruin=with_ruin))
    return [r.hash for r in rank_by_validation_sharpe(study, [_Result(h) for h in hashes])]


def test_a_bankrupt_member_ranks_last_instead_of_refusing_the_set() -> None:
    """一个破产成员加两个有偿付能力的成员仍构成三项排名，不应视为错误。"""
    rows = [("solid", 1.2, 0.0), ("broke", None, 1.0), ("better", 2.0, 0.0)]
    assert _rank(rows, ["solid", "broke", "better"]) == ["better", "solid", "broke"]


def test_the_bankrupt_member_is_never_the_selection() -> None:
    """`best_validation_sharpe` 会取首项，因此将破产成员置于末位就是全部保护措施。"""
    rows = [("broke", None, 1.0), ("thin", -0.4, 0.0)]
    assert _rank(rows, ["broke", "thin"])[0] == "thin"


def test_several_bankrupt_members_keep_a_deterministic_order() -> None:
    """不可排名成员之间出现并列时，应按身份打破平局，与可排名成员采用相同规则。"""
    rows = [("b", None, 1.0), ("a", None, 1.0), ("live", 0.1, 0.0)]
    assert _rank(rows, ["b", "a", "live"]) == ["live", "a", "b"]


def test_a_null_sharpe_without_the_ruin_flag_still_refuses() -> None:
    """这是 Sharpe 为空的另一种原因，仍表示运行失败。"""
    rows = [("measured", 0.5, 0.0), ("unmeasured", None, 0.0)]
    with pytest.raises(ValueError, match="no validation Sharpe recorded"):
        _rank(rows, ["measured", "unmeasured"])


def test_a_null_ruin_flag_is_not_a_bankruptcy() -> None:
    """该列为空表示运行早于此项测量，而非运行正常完成。"""
    rows = [("measured", 0.5, None), ("unmeasured", None, None)]
    with pytest.raises(ValueError, match="no validation Sharpe recorded"):
        _rank(rows, ["measured", "unmeasured"])


def test_a_registry_without_the_column_keeps_the_old_rule() -> None:
    """写入时间早于 #920：当时根本没有 `ruin` 列，因此空 Sharpe 只有一种含义。"""
    rows = [("measured", 0.5, None), ("unmeasured", None, None)]
    with pytest.raises(ValueError, match="no validation Sharpe recorded"):
        _rank(rows, ["measured", "unmeasured"], with_ruin=False)


def test_an_all_solvent_ranking_is_unchanged() -> None:
    """在常规情况下，排序结果必须与破产标记列出现前完全一致。"""
    rows = [("mid", 1.0, 0.0), ("top", 3.0, 0.0), ("low", -1.0, 0.0)]
    assert _rank(rows, ["mid", "top", "low"]) == ["top", "mid", "low"]
