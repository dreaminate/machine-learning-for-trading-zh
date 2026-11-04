#!/usr/bin/env python3
"""ML4T 图书代码库的 AST 导入扫描器。

遍历源码树中的每个 ``.py`` 文件，提取第三方顶层导入，并按 Docker 镜像
（ml4t / py312 / benchmark / rapids）分类。扫描器是 ``test_all_imports.py``
和 ``tests/test_import_coverage.py`` 检测漂移所依据的权威来源：若新章节引入了
读者所构建镜像中未安装的依赖，扫描器就会标出它。

自动检测仓库自身的模块：仓库树中任何 ``.py`` 文件主名或含有 ``__init__.py``
的包目录都会被视为本地模块并排除。标准库模块通过 ``sys.stdlib_module_names`` 过滤。

用法
-----

作为库使用::

    from envs.scan_imports import scan_repo, classify, IMAGE_OVERRIDES

    external = scan_repo()                 # 第三方导入名称组成的 set[str]
    groups = classify(external)            # {image_id: set[str]}

作为 CLI 使用（在 Docker 容器内或本地）::

    python envs/scan_imports.py                    # 测试 ml4t 镜像
    python envs/scan_imports.py --image py312      # 只测试 py312 包
    python envs/scan_imports.py --list             # 只列出，不导入
    python envs/scan_imports.py --verbose          # 显示所有成功项

退出码：所有预期导入均成功时为 0，否则为 1。
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import importlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# 完全跳过的目录，包括虚拟环境、缓存、归档和 .git
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        ".git",
        "__pycache__",
        "_archive",
        ".agents",
        ".claude",
        ".ruff_cache",
        ".pytest_cache",
        ".github",
        "build",
        "dist",
    }
)

# Python 标准库，通过 3.10+ API 自动过滤
STDLIB: frozenset[str] = frozenset(sys.stdlib_module_names)

# 对不在默认 ml4t 镜像中的包进行 Docker 镜像分类；未列出的包默认归入 ml4t
#
# 新增镜像或依赖时扩展该字典。tests/test_import_coverage.py 要求扫描到的每个依赖
# 要么可在当前镜像导入，要么已分类到其他镜像
IMAGE_OVERRIDES: dict[str, str] = {
    # py312：Python 3.12 镜像，容纳尚无 3.14 wheel 的包
    "signatory": "py312",
    "gensim": "py312",
    # benchmark（第 2/3 章存储层比较：数据库客户端）
    "arcticdb": "benchmark",
    "clickhouse_connect": "benchmark",
    "duckdb": "benchmark",
    "influxdb_client": "benchmark",
    "psycopg2": "benchmark",
    "pykx": "benchmark",
    "questdb": "benchmark",
    "tables": "benchmark",
    # optional：读者可跳过的经纪商与行情数据 SDK
    "databento": "optional",
    "voyageai": "optional",
}

VALID_IMAGES: tuple[str, ...] = ("ml4t", "py312", "benchmark", "rapids", "optional")


def _first_party_names(root: Path) -> set[str]:
    """通过扫描目录树自动检测仓库自身的模块名称。

    若 ``root`` 中存在任意 ``{name}.py`` 文件或 ``{name}/__init__.py`` 包目录，
    该名称就属于仓库自身的模块；扫描时遵守 SKIP_DIRS。
    """
    names: set[str] = set()
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).parts
        # 即使目录被排除在依赖扫描之外，仓库脚本仍属于仓库自身的模块。
        # 测试会将 .github/scripts 加入 sys.path 后导入这些模块。
        if any(p in SKIP_DIRS - {".github"} for p in parts):
            continue
        names.add(path.stem)
        if (path.parent / "__init__.py").exists():
            p = path.parent
            while (p / "__init__.py").exists() and p != root:
                names.add(p.name)
                p = p.parent
    return names


def extract_imports_from_file(path: Path) -> set[str]:
    """通过 AST 从 ``.py`` 文件中提取每个绝对导入的顶层名称。

    遍历整个树，包括函数、``try`` 块和 ``TYPE_CHECKING`` 条件保护内的导入；
    它们仍代表需要在目标环境中解析的真实依赖。

    忽略相对导入（``from . import X``），因为它们指向仓库自身的代码。
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                names.add(node.module.split(".")[0])
    return names


def scan_repo(root: Path | None = None) -> set[str]:
    """返回仓库使用的外部（第三方）顶层导入集合。

    外部是指既不属于 Python 标准库，也不属于本仓库自身的代码。
    仓库自身的模块从文件树中自动检测。
    """
    root = root or REPO_ROOT
    first_party = _first_party_names(root)
    imports: set[str] = set()
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).parts
        if any(p in SKIP_DIRS for p in parts):
            continue
        imports.update(extract_imports_from_file(path))
    return {n for n in imports if n not in STDLIB and n not in first_party}


def classify(imports: set[str]) -> dict[str, set[str]]:
    """使用 ``IMAGE_OVERRIDES`` 按 Docker 镜像划分 ``imports``。

    返回以镜像 ID 为键的字典，预先填入每个已知镜像，
    使下游代码可以依赖所有键均存在。
    """
    groups: dict[str, set[str]] = {image: set() for image in VALID_IMAGES}
    for imp in imports:
        groups[IMAGE_OVERRIDES.get(imp, "ml4t")].add(imp)
    return groups


def try_import(module_name: str) -> tuple[bool, str]:
    """尝试执行 ``importlib.import_module(module_name)``。

    将 FileNotFoundError / NotADirectoryError 视为成功：这些错误发生在包已成功导入，
    但其配置的数据目录在本地不存在时，这并不属于环境安装失败。
    """
    loop: asyncio.AbstractEventLoop | None = None
    try:
        if module_name == "ib_async":
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        importlib.import_module(module_name)
        return True, ""
    except (FileNotFoundError, NotADirectoryError):
        return True, ""
    except ImportError as e:
        return False, f"ImportError: {e}"
    except Exception as e:  # noqa: BLE001 - 报告所有导致导入失败的异常
        return False, f"{type(e).__name__}: {e}"
    finally:
        if loop is not None:
            loop.close()
            asyncio.set_event_loop(None)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan and verify ML4T book imports by Docker image"
    )
    parser.add_argument(
        "--image",
        default=os.environ.get("ML4T_IMAGE", "ml4t"),
        choices=VALID_IMAGES,
        help="Which image's expected imports to verify (default: $ML4T_IMAGE or 'ml4t')",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the scanned imports for the selected image and exit (no import test)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Print successful imports too")
    args = parser.parse_args()

    external = scan_repo()
    groups = classify(external)
    expected = sorted(groups[args.image])

    print(f"ML4T import scanner — image: {args.image}")
    print(f"  scanned {len(external)} external imports across the repo")
    print(f"  {len(expected)} classified for the {args.image!r} image")

    if args.list:
        for pkg in expected:
            print(f"  {pkg}")
        return 0

    failures: list[tuple[str, str]] = []
    successes: list[str] = []
    for pkg in expected:
        ok, err = try_import(pkg)
        if ok:
            successes.append(pkg)
        else:
            failures.append((pkg, err))

    if args.verbose:
        print("\nSuccess:")
        for pkg in successes:
            print(f"  ok   {pkg}")

    if failures:
        print("\nFailed imports:")
        for pkg, err in failures:
            print(f"  FAIL {pkg}: {err[:120]}")
        print(f"\n{len(failures)} failure(s) out of {len(expected)} expected imports")
        return 1

    print(f"\nAll {len(expected)} imports succeeded in the {args.image!r} image.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
