"""配对笔记本必须在 ``.py`` 文件中滤除 papermill 的单元格元数据。

Papermill 会在每个已执行单元格上加盖 ``metadata.papermill`` 标记。若 jupytext 头部没有 ``cell_metadata_filter: tags,-all``，下次执行 ``jupytext --sync`` 时，该标记就会往返写入 ``.py`` 文件；于是笔记本与已提交内容不一致，JupyterLab 内容管理器也会拒绝打开，并显示 ``File Load Error``（公开问题 #372）。

该缺陷在重新执行前不可见：若已提交配对中的 ``.py`` 将标记内联写入，它仍与 ``.ipynb`` 一致，也可以正常打开。曾有五个第 01–05 阶段的笔记本处于这种状态；若对全部 44 个笔记本执行扫描，这五个都会变成 ``notebook-sync`` pre-commit 门控所拒绝的内容。

此前没有任何检查会验证头部设置，因此手动编辑笔记本或使用不含该约定的旧模板新增笔记本，都可能将其删除。

该门控覆盖所有配对的案例研究笔记本。第 06 阶段及之后的修复发现，有 113 个笔记本缺少 ``cell_metadata_filter``，有 5 个源码将标记内联写入。若将测试限定在第 01–05 阶段，下游笔记本就可能在生产执行前再次出现相同问题。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILTER = "tags,-all"


def _paired_notebooks() -> list[Path]:
    """``case_studies`` 下所有配有 ``.py`` 源文件的 ``.ipynb``。"""
    return sorted(
        nb
        for nb in (REPO_ROOT / "case_studies").glob("*/*.ipynb")
        if nb.with_suffix(".py").exists()
    )


@pytest.mark.parametrize("notebook", _paired_notebooks(), ids=lambda p: p.stem)
def test_the_jupytext_header_filters_cell_metadata(notebook: Path) -> None:
    metadata = json.loads(notebook.read_text())["metadata"]
    jupytext = metadata.get("jupytext", {})
    assert jupytext.get("cell_metadata_filter") == REQUIRED_FILTER, (
        f"{notebook.relative_to(REPO_ROOT)} has no cell_metadata_filter, so the next "
        f"production run writes papermill's cell metadata back into its .py and the "
        f"pair stops opening in JupyterLab"
    )


@pytest.mark.parametrize("notebook", _paired_notebooks(), ids=lambda p: p.stem)
def test_the_paired_py_carries_no_papermill_marker(notebook: Path) -> None:
    """从配对文件的另一侧读取过滤器所要阻止的状态。

    若 ``.py`` 单元格标记中包含 ``papermill={...}``，就表示此配对曾完成过一次往返同步。它今天仍能打开，但下次运行时会失去同步，这正是陷阱：如果有人后来重新添加头部设置，却未清除先前遗留的标记，上方的头部检查仍会通过。
    """
    source = notebook.with_suffix(".py").read_text()
    assert "papermill={" not in source, (
        f"{notebook.with_suffix('.py').relative_to(REPO_ROOT)} carries inline papermill "
        f"cell metadata from an earlier run; strip it and re-execute"
    )
