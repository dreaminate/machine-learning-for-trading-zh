"""记录的 commit 必须说明它是否对应运行所读取的代码树。

注册表行中的 `git_commit` 和 `runtime_provenance` 中的 `source_commit`，在写入时都记录为 HEAD，完全不检查 worktree。从带有未提交修改的
checkout 启动的运行，会标注一个不可能生成该结果的源码；而该行看起来却与源码可追溯的行完全相同（ml4t/agent-workspace#1162）。

只能从现在开始添加标记：没有标记的历史行不代表代码树干净，因为用于比较的代码树已经不存在。

此模块仅导入 `utils.runtime` 及标准库，不依赖更重的组件，因此可在不含 torch 的 `test-unit` job 中运行。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from case_studies.utils.runtime import source_commit, worktree_marker


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "model.py").write_text("VERSION = 1\n")
    _git(root, "add", "model.py")
    _git(root, "commit", "-q", "-m", "first")
    return root


def test_a_clean_worktree_records_the_commit_alone(repo: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD")

    assert worktree_marker(repo) == ""
    assert source_commit(repo) == head


def test_a_modified_tracked_file_marks_the_commit(repo: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "model.py").write_text("VERSION = 2\n")

    assert worktree_marker(repo) == "+dirty"
    assert source_commit(repo) == f"{head}+dirty"


def test_an_untracked_file_marks_the_commit_separately(repo: Path) -> None:
    """未跟踪模块仍可导入，因此也属于运行实际读取的内容。

    `git diff --quiet` 检查会漏掉这种情况，因此标记改为读取 `git status --porcelain`。未跟踪文件与 `+dirty` 分开报告，因为它属于较轻的
    失配；此外，`ml4t/agents` 中的 `py_vs_head` 已会在运行级标记中区分两者。
    """
    (repo / "scratch_model.py").write_text("VERSION = 99\n")

    assert worktree_marker(repo) == "+untracked"
    assert source_commit(repo).endswith("+untracked")


def test_a_tracked_change_outranks_an_untracked_file(repo: Path) -> None:
    """两者同时存在时，注册表行必须报告更严重的失配。"""
    (repo / "model.py").write_text("VERSION = 6\n")
    (repo / "scratch_model.py").write_text("VERSION = 99\n")

    assert worktree_marker(repo) == "+dirty"


def test_a_staged_change_marks_the_commit(repo: Path) -> None:
    (repo / "model.py").write_text("VERSION = 3\n")
    _git(repo, "add", "model.py")

    assert worktree_marker(repo) == "+dirty"


def test_committing_the_change_clears_the_marker(repo: Path) -> None:
    (repo / "model.py").write_text("VERSION = 4\n")
    _git(repo, "add", "model.py")
    _git(repo, "commit", "-q", "-m", "second")

    assert worktree_marker(repo) == ""
    assert source_commit(repo) == _git(repo, "rev-parse", "HEAD")


def test_no_repository_is_unknown_rather_than_clean(tmp_path: Path) -> None:
    """无法得出结论时，不能将代码树判为干净。"""
    outside = tmp_path / "not-a-repo"
    outside.mkdir()

    assert worktree_marker(outside) == "+unknown"
    assert source_commit(outside) == "unknown"


def test_the_registry_column_carries_the_same_marker(repo: Path, monkeypatch) -> None:
    """`_git_hash` 会相对于 notebook 所在的工作目录解析路径。"""
    from case_studies.utils.registry.store import _git_hash

    monkeypatch.chdir(repo)
    short = _git(repo, "rev-parse", "--short", "HEAD")
    assert _git_hash() == short

    (repo / "model.py").write_text("VERSION = 5\n")
    assert _git_hash() == f"{short}+dirty"
