"""每个提供 WORKSPACE 参数的笔记本都必须在两个执行层级中遵循该参数。

若 canonical 运行没有提供 workspace，`open_study` 会通过 `Study.regenerate` 进行处理；该函数会沿着生成制品的符号链接写入已发布案例目录。因此，若笔记本只在 preview 分支读取 `WORKSPACE`，它仍会接收该参数、报告指定的 workspace，却将运行记录写入已发布的数据存储；过程中既不会抛出异常，也不会发出警告。2026-09-15，这种情况在 `sp500_options` 中留下了 60 条资产配置记录和 201 个文件（ml4t/agent-workspace#1100），而运行退出状态却报告它已在冻结检查处被拒绝。

导致此问题的代码形式是：调用 `open_study` 时传入 workspace，但将 `execution_tier="preview"` 硬编码。整个代码库都会传入 `EXECUTION_TIER` 参数，因此 canonical 分支也会据此路由；本测试要求每个笔记本都符合这一约定。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CASE_STUDIES = REPO_ROOT / "case_studies"


def _workspace_notebooks() -> list[Path]:
    return sorted(
        path
        for path in CASE_STUDIES.glob("*/[0-9]*.py")
        if 'WORKSPACE: str = ""' in path.read_text()
    )


def unrouted_open_study_calls(source: str) -> list[str]:
    """报告所有在固定执行层级下接收 workspace 的 `open_study` 调用。

    执行层级必须作为笔记本自身的 `EXECUTION_TIER` 参数传入调用。若使用字符串字面量，就会将调用固定到某个层级；目前唯一被固定的层级是 preview，而这正是缺陷所在：canonical 分支因此不会继续传递 workspace。
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name != "open_study":
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        if "workspace" not in keywords:
            continue
        tier = keywords.get("execution_tier")
        if isinstance(tier, ast.Constant):
            found.append(f"line {node.lineno}: execution_tier={tier.value!r}")
    return found


@pytest.mark.parametrize("path", _workspace_notebooks(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_a_notebook_offering_a_workspace_routes_it_at_both_tiers(path: Path) -> None:
    unrouted = unrouted_open_study_calls(path.read_text())
    assert not unrouted, (
        f"{path.relative_to(REPO_ROOT)} declares a WORKSPACE parameter and opens its study with "
        f"a hardcoded tier: {'; '.join(unrouted)}. A canonical run given a workspace then falls "
        "through to Study.regenerate and registers in the released case directory while the "
        "caller reads the workspace. Pass execution_tier=EXECUTION_TIER and "
        "workspace=WORKSPACE or None."
    )


def test_the_checker_reports_the_shape_it_exists_to_catch() -> None:
    """负向对照：#1100 修复前所有已修复笔记本曾采用的代码形式。"""
    unrouted = unrouted_open_study_calls(
        'WORKSPACE: str = ""\n'
        'if EXECUTION_TIER == "preview":\n'
        "    study = open_study(\n"
        "        CASE_STUDY_ID,\n"
        '        execution_tier="preview",\n'
        "        workspace=WORKSPACE,\n"
        "    )\n"
    )
    assert unrouted == ["line 3: execution_tier='preview'"]


def test_the_checker_passes_the_shape_the_fleet_uses() -> None:
    assert not unrouted_open_study_calls(
        'WORKSPACE: str = ""\n'
        "study = open_study(\n"
        "    CASE_STUDY_ID,\n"
        "    execution_tier=EXECUTION_TIER,\n"
        "    workspace=WORKSPACE or None,\n"
        ")\n"
    )


def test_every_case_study_with_a_workspace_parameter_is_covered() -> None:
    """若检查器没有选中任何内容，就会空洞地通过；因此应明确说明其检查对象。"""
    notebooks = _workspace_notebooks()
    case_studies = {path.parent.name for path in notebooks}
    assert len(notebooks) > 100, f"only {len(notebooks)} notebooks declare a WORKSPACE parameter"
    assert len(case_studies) == 9, sorted(case_studies)
