#!/usr/bin/env python3
"""基于 AST 扫描 ML4T 代码库的 import。

遍历源代码树中的每个 ``.py`` 文件，提取第三方顶层 import，并按 Docker 镜像
ml4t、py312、benchmark、rapids 分类。``test_all_imports.py`` 与
``tests/test_import_coverage.py`` 以该扫描结果为依赖漂移的事实来源。若新章节引入的依赖
未安装在读者构建的镜像中，扫描器会报告问题。

第一方模块自动识别：仓库中任意 ``.py`` stem 或含 ``__init__.py`` 的包目录都视为本地
模块并排除。标准库通过 ``sys.stdlib_module_names`` 过滤。

用法
----

作为库调用：

    from envs.scan_imports import scan_repo, classify, IMAGE_OVERRIDES

    external = scan_repo()                 # set[str] of 3rd-party import names
    groups = classify(external)            # {image_id: set[str]}

作为 CLI 在 Docker 容器或本地运行：

    python envs/scan_imports.py                    # 测试 ml4t 镜像
    python envs/scan_imports.py --image py312      # 只测试 py312 包
    python envs/scan_imports.py --list             # 仅列出，不导入
    python envs/scan_imports.py --verbose          # 显示全部成功项

全部预期 import 成功时退出码为 0，否则为 1。
"""

from __future__ import annotations

import argparse
import ast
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
    "pfhedge": "py312",
    "causalimpact": "py312",  # tfcausalimpact（TFP BSTS）；第 15 章 06，要求 py<3.13
    # benchmark：第 2、3 章存储层比较所需数据库 client
    "arcticdb": "benchmark",
    "clickhouse_connect": "benchmark",
    "duckdb": "benchmark",
    "influxdb_client": "benchmark",
    "psycopg2": "benchmark",
    "pykx": "benchmark",
    "questdb": "benchmark",
    "tables": "benchmark",
    # 可选：读者可跳过的 broker 与市场数据 SDK
    "alpaca": "optional",
    "ib_async": "optional",
    "okx": "optional",
    "databento": "optional",
    "voyageai": "optional",
    # 可选：notebook 通过 try/except ImportError 提供回退路径，读者可按需安装
    "openai": "optional",  # 第 22 章 02、第 24 章 agents 的备选 LLM provider
}

VALID_IMAGES: tuple[str, ...] = ("ml4t", "py312", "benchmark", "rapids", "optional")


def _first_party_names(root: Path) -> set[str]:
    """扫描代码树，自动识别第一方模块名。

    在遵守 SKIP_DIRS 的前提下，只要 ``root`` 内存在 ``{name}.py`` 或
    ``{name}/__init__.py``，该名称即视为第一方模块。
    """
    names: set[str] = set()
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).parts
        if any(p in SKIP_DIRS for p in parts):
            continue
        names.add(path.stem)
        if (path.parent / "__init__.py").exists():
            p = path.parent
            while (p / "__init__.py").exists() and p != root:
                names.add(p.name)
                p = p.parent
    return names


def extract_imports_from_file(path: Path) -> set[str]:
    """通过 AST 提取 ``.py`` 文件中的全部绝对顶层 import 名称。

    遍历整棵 AST，包括函数、``try`` block 和 ``TYPE_CHECKING`` guard 中的 import；
    这些依赖仍需在目标环境中可解析。相对 import（``from . import X``）指向第一方代码，
    因此忽略。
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
    """返回仓库使用的第三方顶层 import 集合。

    第三方指既不属于 Python 标准库，也不属于本仓库第一方代码；第一方模块从文件树
    自动识别。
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
    """根据 ``IMAGE_OVERRIDES`` 按 Docker 镜像划分 ``imports``。

    返回以 image id 为 key 的字典，并预先加入全部已知镜像，保证下游可依赖所有 key 存在。
    """
    groups: dict[str, set[str]] = {image: set() for image in VALID_IMAGES}
    for imp in imports:
        groups[IMAGE_OVERRIDES.get(imp, "ml4t")].add(imp)
    return groups


def try_import(module_name: str) -> tuple[bool, str]:
    """尝试执行 ``importlib.import_module(module_name)``。

    FileNotFoundError 与 NotADirectoryError 视为成功。这通常表示包本身可导入，只是其配置的
    数据目录在本地不存在，不属于环境安装失败。
    """
    try:
        importlib.import_module(module_name)
        return True, ""
    except (FileNotFoundError, NotADirectoryError):
        return True, ""
    except ImportError as e:
        return False, f"ImportError: {e}"
    except Exception as e:  # noqa: BLE001 - 报告所有导致导入失败的异常
        return False, f"{type(e).__name__}: {e}"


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
