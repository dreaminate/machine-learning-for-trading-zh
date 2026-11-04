"""每本 risk-overlay 笔记本都必须遵循 launcher 传入的宽度。

这是 `test_allocation_width_is_overridable.py` 的后续阶段对应测试；此前缺少本测试，因此其中检查的分歧在 stage-06 重建后仍然存在。
每个案例研究都声明 `backtest.sweep.top_n_predictions.risk_overlay: 1`，所以发布设计是每个标签对应一个 parent，笔记本的选择结果一致，
但取得该值的方式不同。其中四本通过 `TOP_N_COMBOS` 读取声明；`cme_futures`、`crypto_perps_funding` 和 `fx_pairs` 将相同的 1 写成字面量：
`rank_by_validation_sharpe(...)[0]`、`CandidateSet.one(...).best_validation_sharpe()`、`min(eligible, key=...)`；而 `us_equities_panel`
读取了声明，却没有绑定任何参数。以更宽的宽度启动时，四本笔记本都以 0 退出，仍登记声明宽度生成的行，并打印一条提示
`Passed unknown parameter: TOP_N_COMBOS`。2026-09-20 测量时，周末 sweep 的 risk 阶段都以宽度 1 运行，却报告宽度 999。

断言沿用 allocation 测试中的三项，理由也相同；此外还增加了一项，指出本阶段特有的失败：笔记本读取了声明宽度，但 override 没有传到该语句。

`sp500_options` 属于豁免项；这项豁免由实际条件决定，而非仅凭清单中的名称：它没有声明 position-level 或 portfolio-level 风险控制，
因此其 risk 笔记本不会登记任何内容，也没有待设置宽度的网格。若这一条件不再成立，`test_the_exemption_is_earned` 就会失败；这个负向对照
确保豁免仍有依据。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from tests.pm_helpers import (
    PARAMETERS_CELL_MARKER,
    _papermill_visible,
    _percent_cell_bounds,
    parameters_cell_names,
)

CASE_STUDIES = Path(__file__).resolve().parents[1] / "case_studies"
WIDTH_PARAMETER = "TOP_N_COMBOS"
DECLARED_WIDTH_HELPER = "get_top_n_predictions"


def _declares_no_controls(case_study: str) -> bool:
    return not get_position_risk_controls(case_study) and not get_portfolio_risk_controls(
        case_study
    )


def _risk_notebooks() -> list[Path]:
    return sorted(
        path
        for path in CASE_STUDIES.glob("*/*_risk_management.py")
        if not _declares_no_controls(path.parent.name)
    )


def _parameter_cell_spans(source: str) -> list[tuple[int, int]]:
    return [
        (lo, hi)
        for header, lo, hi in _percent_cell_bounds(source)
        if PARAMETERS_CELL_MARKER in header
    ]


def _depends_on_the_override(tree: ast.Module, call: ast.Call) -> bool:
    """检查 `TOP_N_COMBOS` 是否能到达读取声明宽度的语句。"""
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
        if isinstance(current, ast.IfExp) and mentions(current.test):
            return True
        current = getattr(current, "parent", None)
    return False


def test_every_case_study_has_a_risk_notebook_to_check() -> None:
    """下方所有测试检查的都是 glob 结果，因此结果为空时它们都会通过。"""
    found = {path.parent.name for path in CASE_STUDIES.glob("*/*_risk_management.py")}
    expected = {path.name for path in CASE_STUDIES.iterdir() if (path / "config").is_dir()}
    assert found == expected, f"risk notebooks missing for {sorted(expected - found)}"


def test_the_exemption_is_earned() -> None:
    """只有当 `sp500_options` 未声明任何风险控制时，才会在上方跳过它。"""
    exempt = {
        path.parent.name
        for path in CASE_STUDIES.glob("*/*_risk_management.py")
        if _declares_no_controls(path.parent.name)
    }
    assert exempt == {"sp500_options"}, (
        f"the set of case studies declaring no risk controls moved to {sorted(exempt)}; a new "
        "member needs its own reasoning and a departing one needs the width parameter"
    )
    assert get_top_n_predictions("sp500_options", "risk_overlay") >= 1, (
        "sp500_options still declares a risk_overlay width, so the declaration and the empty "
        "control set disagree about whether this stage sweeps anything"
    )


def test_every_case_study_declares_one_parent_per_label() -> None:
    """这是发布时采用的宽度；它也解释了为何笔记本中的字面量 `1` 不易被发现。"""
    declared = {
        path.parent.name: get_top_n_predictions(path.parent.name, "risk_overlay")
        for path in CASE_STUDIES.glob("*/*_risk_management.py")
    }
    assert set(declared.values()) == {1}, (
        f"the declared risk-overlay widths are no longer uniform: {declared}. That is allowed, "
        "but this test's premise - that a hardcoded 1 agrees with every declaration and so "
        "cannot be caught by comparing results - no longer holds."
    )


@pytest.mark.parametrize("notebook", _risk_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_the_parameters_cell_binds_the_width(notebook: Path) -> None:
    assert WIDTH_PARAMETER in parameters_cell_names(notebook), (
        f"{notebook.parent.name}/{notebook.name} does not bind {WIDTH_PARAMETER} in its "
        "parameters cell, so papermill drops an override and the overlay grid sits on the "
        "number setup.yaml declares while the run exits 0"
    )


@pytest.mark.parametrize("notebook", _risk_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_papermill_can_see_the_width(notebook: Path) -> None:
    """确保 `Passed unknown parameter` 仍表示参数未知，而不会误报已生效的参数。"""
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


@pytest.mark.parametrize("notebook", _risk_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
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
            "is accepted and the overlay grid sits on the declared number"
        )
