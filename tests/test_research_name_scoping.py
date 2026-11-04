"""隔离缩减运行时，必须隔离整个数据链，而不只是其写入部分。

`POPULATION_NAME` 会为运行所发布的总体指定独立名称，但读取的总体没有独立名称。因此第 14、15、16 阶段会按 canonical 名称解析上游总体，却以隔离名称发布结果。在包含 canonical 总体的工作区中，它会根据完整基线配置资产，并将结果冻结在一个表面上表示“已缩减”的名称下；在全新工作区中则会抛出异常，因此发生数据污染的情形只会出现在数据已存在的地方。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from case_studies.research import research_name

NOTEBOOKS = Path(__file__).resolve().parents[1] / "case_studies" / "fx_pairs"

CANONICAL = [
    ("fx_pairs", "validation-predictions", "fx_pairs:validation-predictions"),
    ("fx_pairs", "equal-weight-baselines", "fx_pairs:equal-weight-baselines"),
    ("fx_pairs", "allocation-backtests", "fx_pairs:allocation-backtests"),
    ("fx_pairs", "cost-sensitivity-backtests", "fx_pairs:cost-sensitivity-backtests"),
    ("fx_pairs", "risk-overlay-backtests", "fx_pairs:risk-overlay-backtests"),
    ("fx_pairs", "holdout-candidates", "fx_pairs:holdout-candidates"),
    (
        "fx_pairs",
        "fwd_ret_5d:equal-weight-candidates",
        "fx_pairs:fwd_ret_5d:equal-weight-candidates",
    ),
]


@pytest.mark.parametrize(("case_study", "suffix", "expected"), CANONICAL)
def test_an_unscoped_name_is_the_published_name(case_study, suffix, expected) -> None:
    """总体在同一名称下不可变，因此这些字符串不能随意修改。通过辅助函数路由时必须原样生成名称；分隔符一旦变化，就会使所有沿用旧名称发布的总体变成孤儿记录。"""
    assert research_name(case_study, suffix) == expected
    assert research_name(case_study, suffix, scope="") == expected


def test_a_scope_isolates_every_name_it_touches() -> None:
    """原缺陷是在相关名称已隔离时，另一个名称仍为 canonical。因此本测试要确认作用域隔离后不再残留任何 canonical 名称。"""
    scope = "fx_pairs:preflight-baselines"
    scoped = {research_name("fx_pairs", suffix, scope=scope) for _, suffix, _ in CANONICAL}
    canonical = {expected for _, _, expected in CANONICAL}

    assert scoped.isdisjoint(canonical)
    assert len(scoped) == len(CANONICAL), "scoping collapsed two distinct names into one"
    assert all(name.startswith(f"{scope}:") for name in scoped)


def _is_research_name(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "research_name"
    )


def test_every_population_name_in_the_fx_phase_two_chain_is_scoped() -> None:
    """读写双方是否一致只能跨笔记本观察，因此本测试会读取笔记本源码。

    辅助函数的单元测试无法发现该缺陷：双方调用的函数都正确，只是其中一方根本没有调用该辅助函数。此前代码会导致 `14_portfolio_management` 直接解析 `f"{CASE_STUDY_ID}:equal-weight-baselines"`，而 `13_backtest` 发布的却是隔离名称；本测试能够发现这种差异。

    使用 `ast` 而非正则表达式。本测试替代的正则要求调用的左括号与 `name=` 之间不能出现 `)`，因此 `OfficialPopulation.one(open_study(...), name=...)` 完全无法匹配，违规列表也会保持为空；即使源码中存在本测试旨在捕捉的问题，检查仍会通过。检查器“没有找到任何内容”和“没有发现任何问题”必须可区分，因此下方既断言违规项，也断言数量。
    """
    receivers = {"OfficialPopulation", "CandidateSet"}
    methods = {"one", "create"}
    unscoped: list[str] = []
    checked = 0
    for stem in ("13_backtest", "14_portfolio_management", "15_risk_management", "16_costs"):
        tree = ast.parse((NOTEBOOKS / f"{stem}.py").read_text(encoding="utf-8"))
        # 名称可以先赋给局部变量，但这并不能绕过规则：赋值来源仍必须是 `research_name`。这种写法可让笔记本将同一名称同时传给
        # `create` 和 `population_supersedes`，避免重复编写两次调用后名称逐渐不一致。只有右值为 `research_name(` 调用的赋值才算数，因此赋给变量的 f-string 仍会被拒绝。
        from_research_name = {
            target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and _is_research_name(node.value)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr not in methods:
                continue
            if not (isinstance(func.value, ast.Name) and func.value.id in receivers):
                continue
            name_kw = next((k for k in node.keywords if k.arg == "name"), None)
            if name_kw is None:
                continue
            checked += 1
            expr = name_kw.value
            scoped = _is_research_name(expr) or (
                isinstance(expr, ast.Name) and expr.id in from_research_name
            )
            if not scoped:
                unscoped.append(f"{stem}: {func.value.id}.{func.attr} name={ast.unparse(expr)}")

    assert not unscoped, (
        "a population name that does not go through research_name cannot be isolated, "
        "so a narrowed run reads or writes the canonical one: " + "; ".join(unscoped)
    )
    assert checked >= len(CANONICAL), (
        f"only {checked} population name(s) found across the four notebooks, fewer than the "
        f"{len(CANONICAL)} canonical names they publish and read. The scan is not reaching "
        "the calls, so an unscoped name would not be reported either"
    )
