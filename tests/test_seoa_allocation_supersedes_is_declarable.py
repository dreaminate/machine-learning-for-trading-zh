"""笔记本重新赋值的内容不算参数；本冻结规则需要的正是这个参数。

`15_portfolio_management` 会发布 official allocation population；若成员发生变化，`OfficialPopulation.create` 会要求调用方指定它要替代的
快照。运行通过 `SUPERSEDES_ALLOCATION_POPULATIONS` 指明该快照。

直到 2026-09-18，这个映射都在普通单元格中赋值，而非在 `parameters` 单元格中赋值。Papermill 会紧接着 `parameters` 单元格注入覆盖项，
因此已提交的字面值会在之后运行，并在 `population_supersedes` 读取前覆盖注入值。私有运行按要求传入了准确声明，却仍被当作未传入任何内容而拒绝：

    ValueError: a changed population named
    'sp500_equity_option_analytics-allocation-fwd_ret_5d-fe0f6ceeb71c'
    must explicitly supersedes b718079501e6

同一冻结规则约束的另外两本笔记本都将它作为真正的参数：`cme_futures` 使用 `SUPERSEDES_ALLOCATION_POPULATION`，
`crypto_perps_funding` 使用 `SUPERSEDES_ALLOCATION`。因此，只有这本笔记本无法从源码外部满足冻结要求。

测试固定了两项要求：名称必须是参数，且之后不能在模块级重新赋值任何参数，因为后者会静默撤销前者。
"""

from __future__ import annotations

import ast
from pathlib import Path

CASE_STUDY = "sp500_equity_option_analytics"
REPO_ROOT = Path(__file__).parent.parent
NOTEBOOK = REPO_ROOT / "case_studies" / CASE_STUDY / "15_portfolio_management.py"
SUPERSEDES = "SUPERSEDES_ALLOCATION_POPULATIONS"


def _source() -> str:
    return NOTEBOOK.read_text()


def _parameters_cell_bounds(source: str) -> tuple[int, int]:
    """返回带 `parameters` 标签单元格正文的 1-based [start, end) 行号。"""
    lines = source.splitlines()
    start = None
    for i, line in enumerate(lines, start=1):
        if line.startswith("# %%") and "parameters" in line:
            start = i + 1
            break
    assert start is not None, f"{NOTEBOOK.name} has no cell tagged parameters"
    for i in range(start, len(lines) + 1):
        if lines[i - 1].startswith("# %%"):
            return start, i
    return start, len(lines) + 1


def _module_level_assignments(source: str) -> list[tuple[str, int]]:
    """返回所有模块级绑定对应的 (name, lineno)，包括带类型注解的绑定。"""
    names: list[tuple[str, int]] = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                names.append((target.id, node.lineno))
    return names


def test_the_allocation_supersedes_map_is_a_papermill_parameter() -> None:
    source = _source()
    start, end = _parameters_cell_bounds(source)
    in_cell = [name for name, lineno in _module_level_assignments(source) if start <= lineno < end]
    assert SUPERSEDES in in_cell, (
        f"{SUPERSEDES} is not assigned in the parameters cell of {NOTEBOOK.name}, so papermill "
        "cannot set it and the allocation freeze cannot be satisfied from outside the source"
    )


def test_no_parameter_is_reassigned_after_the_parameters_cell() -> None:
    """这是同一缺陷的一般形式，也是它此前难以发现的原因。

    注入的覆盖值会写在 parameters 单元格之后。任何后续的同名模块级绑定都会将它丢弃，却不会产生任何提示。
    """
    source = _source()
    start, end = _parameters_cell_bounds(source)
    assignments = _module_level_assignments(source)
    parameters = {name for name, lineno in assignments if start <= lineno < end}
    clobbered = sorted(
        {
            f"{name} (line {lineno})"
            for name, lineno in assignments
            if name in parameters and lineno >= end
        }
    )
    assert not clobbered, (
        f"{NOTEBOOK.name} re-assigns parameters after the parameters cell, which discards "
        f"whatever papermill injected: {', '.join(clobbered)}"
    )
