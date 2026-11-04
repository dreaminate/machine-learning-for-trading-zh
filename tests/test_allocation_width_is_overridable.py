"""所有 allocation 笔记本都必须遵守启动器传入的宽度。

Papermill 会将给定的每个参数注入单独的单元格，因此该名称在运行时总会绑定。override 是否生效，取决于笔记本是否读取它。
四本 allocation 笔记本会无条件调用 `get_top_n_predictions`，却从不读取 `TOP_N_PREDICTIONS`；因此，即使运行时传入该参数，sweep 仍按 `setup.yaml`
声明的宽度运行，只在几百条日志中打印一条提示性的 `Passed unknown parameter`，然后**以 0 退出**——registry 新增了行，所有 identity 和隔离检查都通过，
但没有任何提示说明宽度未生效。2026-09-18，这导致一次针对 `sp500_options` 的完整 canonical-tier sweep 被以 999 为宽度启动，而它只推进了 46 个 prediction set；
最终仅因一个私有 pin 记录了 sweep 实际未达到的数值才被发现（`ml4t/agent-workspace#1200`）。

设置了三项断言，因为其中任一项都能捕获另外两项可能漏掉的问题：

- 参数单元会绑定该名称。Papermill 注入的单元紧跟在参数单元之后，因此若笔记本没有绑定该名称，该名称就只来自注入；任何未传入该名称的运行都会触发 `NameError`。
- Papermill 的 inspector 能在参数单元中看到该名称。这并不决定 override 是否会生效——2026-09-19 的测量显示，包含 `X: int | None = None` 的单元仍会接收
  `X = 111` 并打印它——但 inspector 会控制 `Passed unknown parameter` 警告；若它无法解析某个名称，就会对笔记本确实会使用的参数错误地发出该警告。
  这是此类故障唯一的运行时信号，发出错误警告比没有警告更糟。
- `TOP_N_PREDICTIONS` 必须传递到读取已声明宽度的语句；否则 override 虽然绑定，随后却会被覆盖。这正是实际缺陷，也是 `fx_pairs` 曾出现的情况：
  名称已绑定，却只有缩减守卫读取它，而宽度实际来自 `TOP_N_CONFIGS`。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.pm_helpers import (
    PARAMETERS_CELL_MARKER,
    _papermill_visible,
    _percent_cell_bounds,
    parameters_cell_names,
)

CASE_STUDIES = Path(__file__).resolve().parents[1] / "case_studies"
WIDTH_PARAMETER = "TOP_N_PREDICTIONS"
DECLARED_WIDTH_HELPER = "get_top_n_predictions"


def _allocation_notebooks() -> list[Path]:
    return sorted(CASE_STUDIES.glob("*/*_portfolio_management.py"))


def _parameter_cell_spans(source: str) -> list[tuple[int, int]]:
    return [
        (lo, hi)
        for header, lo, hi in _percent_cell_bounds(source)
        if PARAMETERS_CELL_MARKER in header
    ]


def _depends_on_the_override(tree: ast.Module, call: ast.Call) -> bool:
    """判断 `TOP_N_PREDICTIONS` 是否能传递到读取已声明宽度的语句。

    如果外层 `if` 检查了该变量，则已声明宽度是 fallback；如果赋值表达式中包含该变量，则已声明宽度是其中一个分支。
    既不以该变量作为守卫、也不引用它的调用，都会覆盖启动器传入的值。
    """
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]

    def mentions(node: ast.AST | None) -> bool:
        return node is not None and any(
            isinstance(name, ast.Name) and name.id == WIDTH_PARAMETER for name in ast.walk(node)
        )

    current: ast.AST | None = call
    while current is not None:
        if isinstance(current, ast.If) and mentions(current.test):
            return True
        if isinstance(current, (ast.Assign, ast.AnnAssign)) and mentions(current.value):
            return True
        current = getattr(current, "parent", None)
    return False


def test_every_case_study_has_an_allocation_notebook_to_check() -> None:
    """后续所有检查都针对该 glob 的结果；若结果为空，全部检查都会被跳过。"""
    found = {path.parent.name for path in _allocation_notebooks()}
    expected = {path.name for path in CASE_STUDIES.iterdir() if (path / "config").is_dir()}
    assert found == expected, f"allocation notebooks missing for {sorted(expected - found)}"


@pytest.mark.parametrize(
    "notebook", _allocation_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_the_parameters_cell_binds_the_width(notebook: Path) -> None:
    assert WIDTH_PARAMETER in parameters_cell_names(notebook), (
        f"{notebook.parent.name}/{notebook.name} does not bind {WIDTH_PARAMETER} in its "
        "parameters cell, so papermill drops an override and the sweep runs at the width "
        "setup.yaml declares while exiting 0"
    )


@pytest.mark.parametrize(
    "notebook", _allocation_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_papermill_can_see_the_width(notebook: Path) -> None:
    """确保 `Passed unknown parameter` 始终是有效信号，不会对笔记本实际使用的名称误报。"""
    assert notebook.with_suffix(".ipynb").exists(), f"{notebook} has no paired notebook"
    visible = _papermill_visible(notebook)
    assert visible is not None, (
        f"papermill could not inspect {notebook.with_suffix('.ipynb').name} at all, which is a "
        "malformed or unreadable notebook rather than a missing parameter"
    )
    assert WIDTH_PARAMETER in visible, (
        f"papermill's inspector cannot see {WIDTH_PARAMETER} in {notebook.parent.name}/"
        f"{notebook.name}; it splits the parameters cell on '=' line by line, so a PEP 604 "
        "annotation or a trailing comment containing '=' hides a name that is bound in plain "
        "Python, and every run that passes the width is told it was unknown"
    )


@pytest.mark.parametrize(
    "notebook", _allocation_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_the_declared_width_is_only_a_fallback(notebook: Path) -> None:
    source = notebook.read_text(encoding="utf-8")
    spans = _parameter_cell_spans(source)
    assert spans, f"{notebook} has no parameters cell"
    tree = ast.parse(source, filename=str(notebook))
    reads_outside_the_cell = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == WIDTH_PARAMETER
        and isinstance(node.ctx, ast.Load)
        and not any(lo <= node.lineno <= hi for lo, hi in spans)
    ]
    assert reads_outside_the_cell, (
        f"{notebook.parent.name}/{notebook.name} binds {WIDTH_PARAMETER} and never reads it, "
        "so an override is accepted and discarded"
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == DECLARED_WIDTH_HELPER
    ]
    assert calls, f"{notebook} never reads the declared width, so nothing sets a default"
    for call in calls:
        assert _depends_on_the_override(tree, call), (
            f"{notebook.parent.name}/{notebook.name} reads the declared width at line "
            f"{call.lineno} without {WIDTH_PARAMETER} reaching that statement, so an override "
            "is accepted and the sweep runs at the width setup.yaml declares"
        )
