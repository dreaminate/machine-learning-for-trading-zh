"""门禁：已提交 notebook 不得泄漏机器特定的绝对路径。

在贡献者机器上执行 notebook 时，``/home/<user>/...`` 等路径可能写入已提交的单元格
输出或 Papermill 元数据，读者不应看到这些信息。本测试扫描每个受版本控制的
``.ipynb``，发现残留即失败。

修复命令：

    uv run python scripts/sanitize_notebook_paths.py

该命令把仓库内部路径改写为相对路径。源码侧辅助函数见此脚本及
``utils.paths.display_path``。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from sanitize_notebook_paths import _iter_notebooks, sanitize_text  # noqa: E402


def test_no_machine_specific_paths_in_committed_notebooks() -> None:
    offenders: list[str] = []
    for nb in _iter_notebooks():
        raw = nb.read_text(encoding="utf-8")
        _, n = sanitize_text(raw)
        if n:
            offenders.append(f"{nb.relative_to(REPO_ROOT)} ({n})")
    assert not offenders, (
        "Notebooks leak machine-specific absolute paths in their committed "
        "outputs/metadata. Run `uv run python scripts/sanitize_notebook_paths.py` "
        "to fix:\n  " + "\n  ".join(offenders)
    )
