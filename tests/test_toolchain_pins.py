"""项目中的 Ruff 必须统一使用同一版本。

Ruff 分别安装在三个位置：开发附加依赖中的 `uv run ruff`、pre-commit 钩子，以及 `lint` CI 作业中的 `uvx ruff@<version>`。只有本测试能确保三处版本一致；版本不同会导致同一代码被格式化成不同结果。0.15.14 曾重写 `21_rl_execution_hedging/07_backtest_with_impact.py` 中已提交的多行 `assert ..., (...)`，而 0.15.8 钩子又将它改回。

这并非外观问题。`notebooks/TEACHING_WORKER.md` 要求工作者先格式化 `.py` 文件、运行 `jupytext --sync`、执行笔记本，然后提交。jupytext 会把 `.py` 源码嵌入 `.ipynb`；因此提交时钩子再次格式化，会让刚执行的笔记本成为其自身源码的过时渲染结果，随后被笔记本同步检查拒绝。工作者只得重新同步、执行并加盖来源标记，尽管笔记本原本并无问题。若本地 Ruff 与 CI 锁定版本不一致，同样会导致 `lint` 作业报错，因为 CI 会格式化贡献者本地 Ruff 判定为格式正确的代码。
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RUFF_PRE_COMMIT = "https://github.com/astral-sh/ruff-pre-commit"


def _pyproject_ruff_pin() -> str:
    """开发附加依赖中锁定的确切版本，例如 "0.15.14"。"""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dev = pyproject["project"]["optional-dependencies"]["dev"]
    pins = [
        match.group(1)
        for spec in dev
        if (match := re.fullmatch(r"ruff==([0-9][^\s;]*)", spec.strip()))
    ]

    assert pins, f"the dev extra must pin ruff exactly (`ruff==X.Y.Z`); found {dev}"
    return pins[0]


def _pre_commit_ruff_rev() -> str:
    """Ruff 钩子的 rev，已去掉开头的 `v`。"""
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())
    revs = [repo["rev"] for repo in config["repos"] if repo.get("repo") == RUFF_PRE_COMMIT]

    assert len(revs) == 1, f"expected exactly one {RUFF_PRE_COMMIT} entry, found {revs}"
    return revs[0].lstrip("v")


def _workflow_ruff_pins() -> set[str]:
    """`lint` 作业通过 `uvx ruff@<version>` 锁定的所有版本。"""
    workflow = (REPO_ROOT / ".github" / "workflows" / "test.yml").read_text()
    pins = set(re.findall(r"uvx\s+ruff@([0-9][^\s]*)", workflow))

    assert pins, "the lint job must pin ruff explicitly (`uvx ruff@X.Y.Z`)"
    return pins


def test_pre_commit_ruff_matches_the_project_pin() -> None:
    assert _pre_commit_ruff_rev() == _pyproject_ruff_pin(), (
        "the ruff pre-commit hook and the project's ruff pin are different versions, "
        "so `uv run ruff format` and `pre-commit run ruff-format` disagree; "
        "bump both together"
    )


def test_ci_ruff_matches_the_project_pin() -> None:
    """第三处安装；此处版本不一致会使 PR 检查变红。"""
    assert _workflow_ruff_pins() == {_pyproject_ruff_pin()}, (
        "the `uvx ruff@...` pins in .github/workflows/test.yml and the project's ruff "
        "pin are different versions, so the lint job rejects formatting a contributor's "
        "own ruff calls clean; bump them together"
    )


def test_the_lock_resolves_the_pinned_ruff() -> None:
    """若锁文件未根据新版本重新生成，安装时就会解析到其他版本。"""
    pin = _pyproject_ruff_pin()
    lock = (REPO_ROOT / "uv.lock").read_text()

    assert f'name = "ruff"\nversion = "{pin}"' in lock, (
        f"uv.lock does not resolve ruff {pin}; run `uv lock` after changing the pin"
    )
