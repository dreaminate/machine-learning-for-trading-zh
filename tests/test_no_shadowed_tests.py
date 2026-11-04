"""任何测试文件都不得重复定义同一测试。

在同一作用域中再次定义 `def test_x` 会悄然覆盖之前的定义，导致前一个函数体永远不执行，也不会有测试报错。`us_equities_panel` 曾在 `tests/test_research_models.py` 中重复定义了一个本来会通过的测试（#601）；保留下来的版本 monkeypatch 了一个已不存在的属性，且没有作出任何断言。pytest 和本仓库配置的代码检查器都不会报告此问题，文件收集到的测试数量也不会变化，因此需要单独检查。

检查范围限定在测试代码库内：其他位置的辅助函数重复属于风格问题，而测试重复定义则等同于缺少一个测试。
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def _duplicate_definitions(tree: ast.AST) -> list[tuple[str, str, int, int]]:
    """返回每个重定义测试的（作用域、名称、首次定义行、覆盖定义行）。"""
    found: list[tuple[str, str, int, int]] = []
    scopes: list[tuple[str, list[ast.stmt]]] = [("module", tree.body)]  # type: ignore[attr-defined]
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            scopes.append((node.name, node.body))
    for scope, body in scopes:
        seen: dict[str, int] = {}
        for stmt in body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not stmt.name.startswith("test"):
                continue
            if stmt.name in seen:
                found.append((scope, stmt.name, seen[stmt.name], stmt.lineno))
            else:
                seen[stmt.name] = stmt.lineno
    return found


def test_no_test_is_defined_twice() -> None:
    offenders: list[str] = []
    files = sorted(TESTS.glob("test_*.py"))
    assert files, f"no test files found under {TESTS}"
    for path in files:
        for scope, name, first, second in _duplicate_definitions(
            ast.parse(path.read_text(encoding="utf-8"))
        ):
            offenders.append(
                f"{path.name}:{second} redefines {name} (first defined at line {first}"
                f"{'' if scope == 'module' else f', in {scope}'}); the first body never runs"
            )
    assert not offenders, "shadowed test definitions:\n  " + "\n  ".join(offenders)
