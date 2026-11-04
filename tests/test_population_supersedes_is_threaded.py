"""每个写入正式总体的调用方都必须能指定所替代的代次。

若调用方未说明要替代哪个代次，`OfficialPopulation.create` 就会拒绝在现有名称下变更成员列表，并在写入时抛出拒绝异常。因此，未接收 `supersedes` 的封装函数无法通过笔记本参数处理这一拒绝：首次有内容变更身份时，扫描就会报错，唯一的解决办法是修改模块。`cme_futures` 的四个回测扫描曾发生过这种情况，本测试用于覆盖这一类问题；`crypto_perps_funding` 的 `freeze_official_model_population` 也记录了同样的缺口。

本测试检查源码而非实时注册表，因为缺陷存在于结构上：在需要该参数的运行发生之前，封装函数都能通过编译、运行并产出正确总体。运行时无法区分是否传递了 `supersedes`，直到该次运行发生才会暴露问题，因此没有更早的行为信号可供断言。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((REPO / "case_studies").glob("*/research_workflow.py"))


def _enclosing_function(tree: ast.Module, node: ast.AST) -> ast.FunctionDef | None:
    for candidate in ast.walk(tree):
        if isinstance(candidate, ast.FunctionDef) and node in set(ast.walk(candidate)):
            return candidate
    return None


def _population_creates(tree: ast.Module) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "create"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "OfficialPopulation"
    ]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.parent.name)
def test_every_population_writer_threads_supersedes(path: Path) -> None:
    tree = ast.parse(path.read_text())
    calls = _population_creates(tree)
    if not calls:
        pytest.skip(f"{path.parent.name} writes no official population here")
    for call in calls:
        keywords = {keyword.arg for keyword in call.keywords}
        assert "supersedes" in keywords, (
            f"{path.relative_to(REPO)}: OfficialPopulation.create on line {call.lineno} does not "
            "pass supersedes, so no caller can name the generation it retires"
        )
        function = _enclosing_function(tree, call)
        assert function is not None, f"{path.relative_to(REPO)}: create call outside a function"
        parameters = {arg.arg for arg in function.args.args + function.args.kwonlyargs}
        assert "supersedes" in parameters, (
            f"{path.relative_to(REPO)}: {function.name} passes supersedes but does not take it, "
            "so the value cannot come from a notebook parameter"
        )
