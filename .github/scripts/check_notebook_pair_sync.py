"""检查：已提交的 ``.ipynb`` 必须与其 Jupytext 配对的 ``.py`` 一致。

若配对 Notebook 的 ``.ipynb`` 比 ``.py`` 新，且内容不一致，JupyterLab 的 Jupytext
内容管理器会拒绝打开它。读者看到的是 ``File Load Error`` 对话框，而非 Notebook；
虽然内容完好，Notebook 看起来却像已损坏。公开议题 #372 正是如此：
Papermill 为 41 份已发布 Notebook 的每个单元格写入了空的 ``tags: []``，而 ``.py`` 中没有这些标签。

这一特定残留由 ``strip_empty_cell_tags.py`` 清理。本检查保护的是*不变量*，而非仅一个成因：
无论是空标签、手工编辑 ``.ipynb``，还是忘记执行 ``jupytext --sync``，
只要使配对内容不一致，都会在到达读者之前被发现。

本检查补充了 ``notebook_provenance.py``：后者检查 ``.ipynb`` 是否为当前 ``.py`` *执行后的结果*，
这里则检查配对文件是否能被*打开*。Notebook 可以通过前者，却仍未通过本检查。

解析 Jupytext 时，先探测 ``sys.executable -m jupytext``，再探测 ``PATH`` 上的 ``jupytext``，
绝不假定两者中的任何一个可用。其他环境遗留的控制台脚本所指向的解释器可能已不再安装该模块，
而它产生的空 stdout 与“已同步”无法区分。2026-10-13，本检查就因此放过了两份从未比较的 Notebook，
随后 CI 拒绝了两者。现在，本检查只使用已经观察到能够运行的工具进行测量，否则报告无法测量。

用法::

    uv run python .github/scripts/check_notebook_pair_sync.py          # 所有配对 Notebook
    uv run python .github/scripts/check_notebook_pair_sync.py a.ipynb b.py  # 仅这些文件（pre-commit）
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_PARTS = {"_reference", ".venv", ".git", ".ipynb_checkpoints"}


def _tracked_notebooks() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith(("_executed_", "_lock_")):
            continue
        out.append(p)
    return sorted(out)


def _selected(argv: list[str]) -> list[Path]:
    """待检查的 Notebook：给定路径对应的配对 .ipynb；未给路径时检查整个仓库。"""
    if not argv:
        return _tracked_notebooks()
    seen: dict[Path, None] = {}
    for a in argv:
        nb = Path(a).resolve().with_suffix(".ipynb")
        if nb.exists() and not (SKIP_PARTS & set(nb.parts)):
            seen[nb] = None
    return sorted(seen)


class JupytextUnusable(RuntimeError):
    """无法运行 `jupytext --diff`，因此从未比较配对文件。"""


def _works(cmd: list[str]) -> bool:
    """`cmd --version` 确实能运行时返回 True。重点就在于实际探测。

    与 diff 分开，是因为 `python -m` 混淆了两种退出情况：“no module named jupytext”
    和“Jupytext 已运行但发现差异”都会返回非零，因此只凭 diff 的退出状态
    无法区分环境损坏与配对文件不同步。
    """
    try:
        r = subprocess.run([*cmd, "--version"], capture_output=True, text=True)
    except OSError:
        return False
    return r.returncode == 0


def _jupytext_cmd() -> list[str]:
    """返回首个能够运行的 Jupytext 调用方式，优先使用本解释器。

    先尝试 `sys.executable -m jupytext`，使检查使用启动自身的环境进行测量。
    以 `jupytext` 控制台脚本作为回退，因为本检查也会在未安装该模块的解释器下运行。
    每个候选都经过探测，而非假定可用：本机 PATH 上有一个已删除环境遗留的脚本，
    启动时会引发 ModuleNotFoundError；它产生的空 stdout 看起来却恰好像“已同步”。
    """
    for cmd in ([sys.executable, "-m", "jupytext"], ["jupytext"]):
        if _works(cmd):
            return cmd
    raise JupytextUnusable(
        "no working jupytext: neither "
        f"`{sys.executable} -m jupytext` nor a `jupytext` on PATH would run"
    )


def pair_diff(nb: Path) -> str:
    """使用 Jupytext 自身比较 Notebook 与其 .py 的差异。空结果表示已同步。

    只有 Jupytext 确实运行了，空 stdout 才意味着“已同步”。PATH 上缺失或损坏的 `jupytext`
    也会产生空 stdout；将其视为一致，会使本检查放过从未查看的配对文件。
    2026-10-13 的实测发现，一个启动即报错的 `~/.local/bin/jupytext` 让本检查及其 pre-commit 钩子
    放过了两份被 Papermill 在每个单元格中写入 `tags: []` 的 Notebook，随后 CI 却判定失败。
    工具无法运行，不等于检查通过。
    """
    py = nb.with_suffix(".py")
    if not py.exists():
        return ""
    try:
        r = subprocess.run(
            [*_jupytext_cmd(), "--diff", str(py), str(nb)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
    except OSError as e:
        raise JupytextUnusable(f"could not execute jupytext: {e}") from e
    # 无论是否打印差异，jupytext --diff 都以状态码 0 退出；上方已经探测过该命令，
    # 因此非零退出意味着工具本身失败。
    if r.returncode != 0:
        raise JupytextUnusable(
            f"jupytext --diff exited {r.returncode} on {py.name}:\n"
            f"{(r.stderr or r.stdout).strip()[-800:]}"
        )
    return r.stdout.strip()


def main(argv: list[str]) -> int:
    try:
        desynced = [nb for nb in _selected(argv) if pair_diff(nb)]
    except JupytextUnusable as e:
        print(f"cannot check notebook/py pairs: {e}", file=sys.stderr)
        print(
            "\nThis is not a passing check - no pair was compared. Install jupytext into the\n"
            "environment running this gate (`uv run python .github/scripts/...` uses the\n"
            "locked one) and re-run.",
            file=sys.stderr,
        )
        return 2
    if not desynced:
        return 0

    print("notebook/py pairs disagree — JupyterLab will refuse to open these:")
    for nb in desynced:
        # 参数可以指向仓库外的文件，例如为复现 CI 失败而解压到临时目录的 PR 版本。
        # 报告这类文件时也应显示路径。
        try:
            shown = nb.relative_to(REPO_ROOT)
        except ValueError:
            shown = nb
        print(f"  {shown}")
    print(
        "\nReaders see a 'File Load Error' dialog, not a notebook (cf. public #372).\n"
        "Fix: `uv run python .github/scripts/strip_empty_cell_tags.py` if it is empty `tags: []`.\n"
        "Otherwise bring the .ipynb forward with the smallest command that covers the edit, and\n"
        "re-execute only if code that computes something changed:\n"
        "  markdown only, including adding/deleting/merging/retagging a markdown cell:\n"
        "    notebook_provenance.py sync-prose <nb.py>\n"
        "  figure alt text, alone or together with any of the above:\n"
        "    notebook_provenance.py sync-alt <nb.py>\n"
        "Both keep every output and the original executed_at. A bare `jupytext --sync` is not the\n"
        "route: it brings the pair into agreement without checking that the outputs still belong\n"
        "to the source, which is the claim the provenance stamp makes."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
