"""seoa 的 CI universe 必须能够实现案例研究声明的网格，而且验证该条件的检查不能藏在 papermill 参数之后。

`cs-sp500_equity_option_analytics` 显示通过，但 `14_backtest` 实际没有执行任何 sweep。两个参数共同造成了这一结果。`MAX_SYMBOLS: 3`
使所有已声明的 `k` 都无法实现，因此 `get_entry_schemes_for` 返回 `[]`，sweep 运行的是 `6 predictions x 0 schemes` 网格。
`TOP_K: 1` 进入 `if TOP_K:` 分支，而可行性检查恰好位于该分支中，因此没有任何提示。下游分析随后汇总了夹具中已存在的 52 个 backtest；
而该任务的绿色标记是案例研究声明完成条件中的七项之一（ml4t/agent-workspace#1084）。

两部分都需要固定，因为单独任一部分都无法封堵该故障：一个能够实现网格的 universe，以及一个任何参数都绕不过的检查。
"""

from __future__ import annotations

import ast
from pathlib import Path

import yaml

from case_studies.utils.sweep_config import get_entry_schemes_for, get_top_k_values_for, load_sweep
from tests.pm_helpers import invocations_for

CASE_STUDY = "sp500_equity_option_analytics"
REPO_ROOT = Path(__file__).parent.parent
NOTEBOOK = REPO_ROOT / "case_studies" / CASE_STUDY / "14_backtest.py"
SWEEPING_NOTEBOOK = f"case_studies/{CASE_STUDY}/14_backtest"
# seoa 未声明 `backtest.long_short`，而 `get_backtest_config` 会将其解析为 False。
LONG_SHORT = False


def _max_symbols() -> int:
    """获取 sweep 笔记本每次运行使用的 universe。

    通过 `invocations_for` 读取，而非直接扫描 `parameters` 块：笔记本现在会针对每个已声明 label 运行一次；只有在每次调用的设置相同的前提下，
    本文件所问的问题——CI universe 能否实现该网格——才对它们都相同。断言这些设置一致，才能用一个数值代表它们。
    """
    overrides = yaml.safe_load((REPO_ROOT / "tests" / "overrides.yaml").read_text())
    caps = {
        run.parameters["MAX_SYMBOLS"]
        for run in invocations_for(overrides[SWEEPING_NOTEBOOK], key=SWEEPING_NOTEBOOK)
    }
    assert len(caps) == 1, f"{SWEEPING_NOTEBOOK}: runs disagree on MAX_SYMBOLS: {sorted(caps)}"
    return caps.pop()


def _declared_labels() -> list[str]:
    return sorted(load_sweep(CASE_STUDY).get("top_k_grid") or {})


def test_the_ci_universe_realizes_every_declared_concentration():
    """必须全部可实现，而非只实现一个。若 universe 只容纳 `ew_top5`，网格仍会有三分之二无法运行。

    `MAX_SYMBOLS: 3` 时没有任何 scheme 可运行，值为 6 时三个 scheme 中只有一个可运行；这两种情况都会失败。
    """
    max_symbols = _max_symbols()
    grid = load_sweep(CASE_STUDY)["top_k_grid"]
    shortfalls = {}
    for label in _declared_labels():
        declared = [int(k) for k in grid[label]]
        realized = get_top_k_values_for(CASE_STUDY, label, max_symbols)
        missing = sorted(set(declared) - set(int(k) for k in realized))
        if missing:
            shortfalls[label] = missing
    assert not shortfalls, (
        f"MAX_SYMBOLS={max_symbols} cannot realize every declared k: {shortfalls}. "
        f"The fixture would assert a grid it does not run."
    )


def test_every_declared_label_admits_an_entry_scheme():
    max_symbols = _max_symbols()
    starved = [
        label
        for label in _declared_labels()
        if not get_entry_schemes_for(CASE_STUDY, label, max_symbols, long_short=LONG_SHORT)
    ]
    assert not starved, f"MAX_SYMBOLS={max_symbols} leaves no entry scheme for {starved}"


def test_a_universe_below_the_smallest_declared_k_realizes_nothing():
    """前提条件：是筛选操作清空了网格，因此上方测试确实有失败的可能。"""
    label = _declared_labels()[0]
    smallest = min(int(k) for k in load_sweep(CASE_STUDY)["top_k_grid"][label])
    assert get_entry_schemes_for(CASE_STUDY, label, smallest, long_short=LONG_SHORT) == []
    assert get_entry_schemes_for(CASE_STUDY, label, smallest + 1, long_short=LONG_SHORT) != []


def test_the_feasibility_check_is_not_behind_a_parameter():
    """网格不可实现时，`get_top_k_values_for` 会引发异常，因此调用它本身就是检查。

    它过去位于 `if TOP_K:` 的 `else` 分支中，因此传入 TOP_K 后，不仅跳过了默认值，也跳过了该检查。修复前的笔记本会使此测试失败。
    """
    tree = ast.parse(NOTEBOOK.read_text())

    calls_under_parameter_branch = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
        if "TOP_K" not in names:
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "get_top_k_values_for"
            ):
                calls_under_parameter_branch.append(node.lineno)

    assert not calls_under_parameter_branch, (
        f"{NOTEBOOK.name} calls get_top_k_values_for inside a branch on TOP_K "
        f"(line {calls_under_parameter_branch}). Supplying TOP_K then skips the "
        f"feasibility check, which is how ml4t/agent-workspace#1084 stayed silent."
    )

    called_somewhere = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "get_top_k_values_for"
        for n in ast.walk(tree)
    )
    assert called_somewhere, f"{NOTEBOOK.name} never calls get_top_k_values_for at all"
