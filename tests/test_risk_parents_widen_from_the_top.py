"""增大 risk-overlay 宽度时，应在原有窄选集上扩展，而非重新排序。

`test_risk_width_is_overridable.py` 会断言每本 risk 笔记本都*读取*所声明的宽度；它检查源码，无法说明宽度为 3 时实际会选中什么。
本测试会实际运行选择过程。

这里固定两个性质；即使参数显然已生效，扩大宽度的过程仍可能违反其中任一项：

* **第一个 parent 始终不变。** 每次已记录运行都按声明的宽度 1 选择，因此若扩大宽度时重新排序，就会悄然把已发布结果改写成另一组结果。
  `ranked[:n]` 必须是前缀，而不是重新筛选。
* **宽度超过总体规模时应返回整个总体**，而非报错或只返回部分记录，因为扩展任务会以 999 为宽度，处理的集合规模只有几十。

此处直接测试 `crypto_perps_funding` 的辅助函数，因为三个实现中只有它是函数，其他两个是在笔记本单元格中的表达式。
`cme_futures` 和 `fx_pairs` 会直接切片同类排名：`rank_by_validation_sharpe(...)[:n]` 和
`sorted(eligible, key=_eligible_order)[:n]`。这些切片依赖前缀性质；本测试在它们共同使用的排名规则上对此进行断言。
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
import pytest

from case_studies.research import comparison
from case_studies.research.comparison import CandidateSet


@dataclass(frozen=True)
class _Opened:
    hash: str
    complete: bool = True


class _Backtests:
    def __init__(self, table: pl.DataFrame) -> None:
        self._table = table

    def table(self, **_: object) -> pl.DataFrame:
        return self._table


class _Study:
    def __init__(self, table: pl.DataFrame) -> None:
        self.backtests = _Backtests(table)


def _set(monkeypatch, rows: list[tuple[str, float]]) -> CandidateSet:
    monkeypatch.setattr(
        comparison,
        "Result",
        type("R", (), {"open": staticmethod(lambda _study, value, **_: _Opened(value))}),
    )
    table = pl.DataFrame(
        {
            "backtest_hash": [name for name, _ in rows],
            "sharpe": [sharpe for _, sharpe in rows],
            "split": ["validation"] * len(rows),
            "execution_tier": ["canonical"] * len(rows),
            "stage": ["allocation"] * len(rows),
            "ruin": [0.0] * len(rows),
        },
        schema_overrides={"sharpe": pl.Float64, "ruin": pl.Float64},
    )
    return CandidateSet(
        study=_Study(table),
        hash="set1",
        name="crypto-signal-allocation-fwd_ret_1d",
        member_kind="backtest",
        members=tuple(name for name, _ in rows),
        comparison_contract={},
    )


ROWS = [("mid", 1.0), ("top", 3.0), ("low", -1.0), ("second", 2.0)]


def test_the_declared_width_selects_what_it_always_did(monkeypatch) -> None:
    candidate_set = _set(monkeypatch, ROWS)
    widened = candidate_set.ranked_validation_sharpe(limit=1)
    assert [result.hash for result in widened] == ["top"]
    assert candidate_set.best_validation_sharpe().hash == "top", (
        "the single-parent path the recorded runs took and the limit=1 slice that replaced it "
        "have to name the same configuration, or every published overlay is attributed to a "
        "parent it was not run over"
    )


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_a_wider_slice_is_a_prefix_of_the_narrow_one(monkeypatch, width: int) -> None:
    candidate_set = _set(monkeypatch, ROWS)
    full = [result.hash for result in candidate_set.ranked_validation_sharpe()]
    assert full == ["top", "second", "mid", "low"]
    assert [result.hash for result in candidate_set.ranked_validation_sharpe(limit=width)] == (
        full[:width]
    )


def test_a_width_above_the_population_returns_the_population(monkeypatch) -> None:
    """扩展任务会以 999 为宽度处理只有几十个成员的集合；这不应视为错误。"""
    candidate_set = _set(monkeypatch, ROWS)
    assert len(candidate_set.ranked_validation_sharpe(limit=999)) == len(ROWS)


def test_a_width_below_one_is_refused(monkeypatch) -> None:
    """零个 parent 会得到空的 overlay 网格，并被报告为已完成的 sweep。"""
    candidate_set = _set(monkeypatch, ROWS)
    with pytest.raises(ValueError, match="limit must be positive"):
        candidate_set.ranked_validation_sharpe(limit=0)
