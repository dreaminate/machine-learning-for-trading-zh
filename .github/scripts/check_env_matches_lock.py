#!/usr/bin/env python3
"""Fail when the environment's installed distributions do not match uv.lock.

`ml4t/ml4t:latest` is the container every chapter and case-study job runs in. It
is built from the lock and drifts from it silently the moment the lock moves: the
image built 2026-07-16 carried `ml4t-models==0.1.0a4` while pyproject moved to
`>=0.1.0a6` on 2026-07-21, so for eleven days public CI ran a dependency set the
repository did not declare. `0.1.0a4`'s IPCA solver was genuinely broken, and the
notebook that failed on it read as a numerical problem, which cost four rounds of
investigation aimed at the notebook.

Nothing compared the two. This does, from inside the environment, with no network:
every installed distribution the lock pins must be at the locked version.

The general trap it closes: when a dev machine and CI disagree on the same code
and data, "different hardware" and "different dependency set" produce identical
symptoms, and only one of them is cheap to check.

## The carve-out is declared, not implicit

`envs/ml4t/Dockerfile` builds the torch stack from the CUDA index rather than from
the lock, so those distributions are a newer build than the lock's by design. They
are named here because an undeclared carve-out is what the LightGBM 4.7 nvlink
failure cost: `lightgbm` was excluded from the lock-derived constraint and then
installed as a floating `>=4.6`, which drifted to a version that could not build.
It is deliberately NOT exempt here - the Dockerfile now pins it to the lock's exact
version, and this check is what holds that.

A distribution `[tool.uv] override-dependencies` names is held to that override's
specifier rather than to the lock, because an override is uv asserting a version
against what the dependency graph asks for and a pip install cannot reproduce it.

Usage:
    python .github/scripts/check_env_matches_lock.py [--lock uv.lock] [--pyproject pyproject.toml]
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from importlib.metadata import distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]

# 镜像有意不按锁文件安装的分发包及其原因。在此列出名称，表示本环境预期使用的版本
# 并非锁文件中的版本。参见 envs/ml4t/Dockerfile：它从 download.pytorch.org
# 安装 torch 的 cu128 构建，并让该 wheel 自身的严格版本固定约束决定其余依赖。
DECLARED_OFF_LOCK = {
    "torch": "built from the cu128 index, newer than the lock's generic build",
    "torchvision": "pinned by the cu128 torch wheel",
    "torchaudio": "pinned by the cu128 torch wheel",
    "triton": "pinned by the cu128 torch wheel",
    "setuptools": "held below 82 by the cu128 torch wheel",
    "pip": "the environment's own installer, from the interpreter, not resolved by the project",
}
# torch 构建严格固定版本的 CUDA 运行时 wheel，按前缀识别。
DECLARED_OFF_LOCK_PREFIXES = ("nvidia-",)


def overridden_dependencies(pyproject_path: Path) -> dict[str, Requirement]:
    """由 `[tool.uv] override-dependencies` 强制锁文件解析的分发包。

    override 表示 uv 强制使用某个版本，覆盖依赖图提出的要求，而 pip 没有对应机制：
    此处覆盖为 `protobuf>=5.0`，是因为 protobuf 4.x 在 Python 3.14 上存在 C 扩展元类缺陷。
    随后锁文件解析为 protobuf 7.35.0，而 `opentelemetry-proto` 要求 `<7.0`。
    在镜像中用 pip 安装会解析为 6.33.6，这样做是正确的。

    因此，被覆盖的分发包应满足 override，而非锁文件。它并非免于检查：
    完全豁免会放过 protobuf 4.x，而 override 正是为了排除这个版本。
    """
    if not pyproject_path.is_file():
        return {}
    project = tomllib.loads(pyproject_path.read_text())
    overrides = (project.get("tool", {}).get("uv", {}) or {}).get("override-dependencies", [])
    parsed = [Requirement(spec) for spec in overrides]
    return {canonical(requirement.name): requirement for requirement in parsed}


def canonical(name: str) -> str:
    """PEP 503 规范化：比较分发包名称时不区分大小写及分隔符形式。"""
    return name.lower().replace("_", "-").replace(".", "-")


def locked_versions(lock_path: Path) -> dict[str, str]:
    """为 uv.lock 解析的每个包返回 {canonical name: version}。"""
    lock = tomllib.loads(lock_path.read_text())
    return {
        canonical(package["name"]): package["version"]
        for package in lock.get("package", [])
        if "version" in package
    }


def installed_versions() -> dict[str, str]:
    """为此处可导入的每个分发包返回 {canonical name: version}。"""
    found: dict[str, str] = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        if name and dist.version:
            found.setdefault(canonical(name), dist.version)
    return found


def is_declared_off_lock(name: str, overridden: dict[str, Requirement] | None = None) -> bool:
    """是否使用锁文件以外的约定来比较此分发包。"""
    return (
        name in DECLARED_OFF_LOCK
        or name in (overridden or {})
        or name.startswith(DECLARED_OFF_LOCK_PREFIXES)
    )


def drift(
    locked: dict[str, str],
    installed: dict[str, str],
    overridden: dict[str, Requirement] | None = None,
) -> list[tuple[str, str, str]]:
    """为每个不一致的分发包返回（名称、要求、已安装版本）。

    只比较既为必需依赖又已安装的分发包。锁文件会解析本环境并不需要的平台专用包和 extra 专用包；
    镜像有意少装一些锁文件中的包，是镜像大小方面的选择，而非漂移。
    对固定版本的包安装*不同版本*，才会使 CI 结果无法归因。

    被覆盖的分发包应与 override 的版本约束比较，而非锁文件中的版本，
    因为前者才是仓库对它实际声明的要求；见 :func:`overridden_dependencies`。
    """
    overridden = overridden or {}
    mismatched = [
        (name, locked[name], version)
        for name, version in installed.items()
        if name in locked and not is_declared_off_lock(name, overridden) and locked[name] != version
    ]
    mismatched += [
        (name, str(requirement.specifier), installed[name])
        for name, requirement in overridden.items()
        if name in installed
        and not requirement.specifier.contains(Version(installed[name]), prereleases=True)
    ]
    return sorted(mismatched)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=REPO_ROOT / "uv.lock")
    parser.add_argument("--pyproject", type=Path, default=REPO_ROOT / "pyproject.toml")
    args = parser.parse_args()

    if not args.lock.is_file():
        print(f"no lock file at {args.lock}", file=sys.stderr)
        return 2

    locked = locked_versions(args.lock)
    installed = installed_versions()
    overridden = overridden_dependencies(args.pyproject)
    mismatched = drift(locked, installed, overridden)
    compared = sum(
        1 for name in installed if name in locked and not is_declared_off_lock(name, overridden)
    )

    print(f"{args.lock} resolves {len(locked)} packages; {len(installed)} are installed here")
    print(f"compared {compared}, off-lock by declaration {len(DECLARED_OFF_LOCK)} + nvidia-*")
    for name, requirement in sorted(overridden.items()):
        state = installed.get(name, "not installed")
        print(f"held to pyproject's override instead of the lock: {requirement} ({state})")

    if not mismatched:
        print(
            f"all {compared} compared distributions are at their locked version, and "
            f"{len(overridden)} at a version their override allows. Not compared: the "
            "declared off-lock names above, and anything the lock does not pin."
        )
        return 0

    print(f"\n{len(mismatched)} installed distributions do not match what is declared:")
    for name, want, have in mismatched:
        print(f"  {name}: {want} required, installed {have}")
    print(
        "\nThis environment is not the one the repository declares, so a result "
        "measured in it is not evidence about this commit. Rebuild the image, or "
        "declare the difference in DECLARED_OFF_LOCK with the reason."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
