"""任何 notebook 都不得屏蔽所有警告；仍有此行为的文件清单只能逐步缩短。

`rules/notebook-standards.md` 的 M2 条款过去要求每个 preamble 都使用 `warnings.filterwarnings("ignore")`，共有 243 个文件照此编写。
2026-09-08 起，该要求收窄了（ml4t/agent-workspace#1096）：按名称抑制噪声消息，并按类别和模块筛选；任何可能报告真实问题的警告都应保留可见，
例如拟合未收敛、溢出或除零。

不能一次性从所有文件中删除这条全局调用。删除它会改动代码单元，因此来源校验门会将 notebook 标记为过期，必须重新执行后才能提交——这是合理的，因为此项修改正是为了让渲染结果显示警告。
因此，这是一项重新执行计划；在此期间，`.github/ci/blanket-warning-filters.txt` 用于保持清单准确：包含该调用的文件必须列入清单，列入清单的文件也必须仍包含该调用。

第二项检查让清单逐步缩短，而不是腐烂。没有它，notebook 修复后清单中仍会残留条目，清单也就无法描述当前代码库；
`.github/ci/unit-test-quarantine.txt` 从另一个方向记录了这种失败：无人列入清单的文件完全没有在任何 CI 任务中运行。
"""

import ast
import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWLIST = REPO_ROOT / ".github/ci/blanket-warning-filters.txt"


def blanket_filter_lines(source: str) -> list[int]:
    """模块级 `warnings.filterwarnings("ignore")` 调用所在的行号。

    只检查模块级且不带参数的形式。规范要求调用时指定类别或模块；位于 `catch_warnings()` 或函数内部的调用只作用于其包裹的范围——
    `tests/test_max_symbols_reduces_a_vectorized_backtest.py` 正是用这一点证明诊断信息能穿过全局过滤器。
    如果改为匹配源码文本，这两种局部调用都会误报；`case_studies/utils/backtest_runner.py` 也会被误报，因为它只在 docstring 中引用了该调用。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found = []
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        func = call.func
        if not isinstance(func, ast.Attribute) or func.attr != "filterwarnings":
            continue
        if not isinstance(func.value, ast.Name) or func.value.id != "warnings":
            continue
        if call.keywords:
            continue
        if len(call.args) == 1 and getattr(call.args[0], "value", None) == "ignore":
            found.append(node.lineno)
    return found


def tracked_python_files() -> list[pathlib.Path]:
    """所有受 Git 跟踪的 .py 文件。使用 `git ls-files` 而非遍历目录，因此 `.venv` 不会被纳入。"""
    out = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [REPO_ROOT / f for f in out]


def listed() -> set[str]:
    lines = ALLOWLIST.read_text().splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}


def carrying() -> set[str]:
    out = set()
    for path in tracked_python_files():
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if blanket_filter_lines(source):
            out.add(path.relative_to(REPO_ROOT).as_posix())
    return out


def test_no_unlisted_file_silences_every_warning() -> None:
    unlisted = sorted(carrying() - listed())
    assert not unlisted, (
        "These files install a blanket warnings.filterwarnings('ignore'), which clause M2 no "
        "longer permits. Filter the noisy messages by name instead, giving a category and a "
        "module, and leave convergence and numerical warnings visible:\n  " + "\n  ".join(unlisted)
    )


def test_no_listed_file_has_already_been_fixed() -> None:
    stale = sorted(listed() - carrying())
    assert not stale, (
        "These files no longer install a blanket filter, so their lines in\n"
        f"{ALLOWLIST.relative_to(REPO_ROOT)} are spent and must be deleted. The list only "
        "means something while it describes the corpus exactly:\n  " + "\n  ".join(stale)
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('import warnings\nwarnings.filterwarnings("ignore")\n', 1),
        ('import warnings\nwarnings.filterwarnings("ignore", category=FutureWarning)\n', 0),
        ('import warnings\nwarnings.filterwarnings("ignore", module="pandas")\n', 0),
        ('import warnings\ndef f():\n    warnings.filterwarnings("ignore")\n', 0),
        ('"""A docstring naming warnings.filterwarnings(\'ignore\')."""\n', 0),
        ('import warnings\nwarnings.filterwarnings("error")\n', 0),
    ],
)
def test_the_detector_reads_the_call_and_not_the_text(source: str, expected: int) -> None:
    assert len(blanket_filter_lines(source)) == expected
