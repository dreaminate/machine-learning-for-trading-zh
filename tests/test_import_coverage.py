"""由扫描器驱动的 import 覆盖测试。

测试使用 ``envs.scan_imports`` 提取全书源码中出现的所有第三方顶层 import，
再确认当前 Docker 镜像应支持的包均可实际导入。

本测试用于检测依赖漂移。章节新增依赖后，扫描器会自动发现，无需人工维护包清单。
如果新包未安装在读者构建的镜像中，或未在 ``IMAGE_OVERRIDES`` 中正确分类，测试会
直接失败，避免读者运行到 notebook 中途才遇到缺失 import。

当前镜像由环境变量 ``ML4T_IMAGE`` 指定，默认值为 ``"ml4t"``。每个 Docker 镜像的
entrypoint 都应设置 ``ML4T_IMAGE=<image-id>``，以测试对应的 import 集合。
"""

from __future__ import annotations

import os

import pytest

from envs.scan_imports import (
    IMAGE_OVERRIDES,
    VALID_IMAGES,
    classify,
    scan_repo,
    try_import,
)

# agent 或 CI 未显式设置 ML4T_IMAGE 时使用的默认镜像
_DEFAULT_IMAGE = "ml4t"


@pytest.fixture(scope="module")
def scanned_imports() -> set[str]:
    """每个测试模块只运行一次扫描器；该操作会遍历整个源码树。"""
    return scan_repo()


@pytest.fixture(scope="module")
def classified(scanned_imports) -> dict[str, set[str]]:
    return classify(scanned_imports)


# -----------------------------------------------------------------------------
# 基本检查：扫描器能够发现依赖
# -----------------------------------------------------------------------------


def test_scanner_discovers_reasonable_number_of_external_imports(scanned_imports) -> None:
    """正常扫描应在 27 章和 9 个案例中发现 50 至 200 个第三方 import。

    数量超出该区间通常说明筛选器失效：过少可能把第三方包误判为标准库或项目内部包，
    过多则可能把所有 import 都归为第三方。
    """
    assert 50 <= len(scanned_imports) <= 200, (
        f"Scanner found {len(scanned_imports)} external imports — "
        "outside the plausible range for this repo"
    )


def test_scanner_finds_core_stack(scanned_imports) -> None:
    """每次扫描都必须发现本书的核心技术栈。"""
    core = {"numpy", "pandas", "polars", "matplotlib", "scipy", "sklearn", "torch"}
    missing = core - scanned_imports
    assert not missing, f"core stack packages not detected: {missing}"


def test_scanner_excludes_stdlib(scanned_imports) -> None:
    """基本回归检查：外部 import 集合中不得出现标准库名称。"""
    stdlib_leak = scanned_imports & {"os", "sys", "json", "pathlib", "re", "ast"}
    assert not stdlib_leak, f"stdlib names leaked into external set: {stdlib_leak}"


def test_scanner_excludes_first_party(scanned_imports) -> None:
    """扫描器必须自动过滤项目内部包名。"""
    first_party_leak = scanned_imports & {
        "utils",
        "data",
        "case_studies",
        "conftest",
    }
    assert not first_party_leak, f"first-party leaked: {first_party_leak}"


def test_scanner_excludes_repository_scripts(scanned_imports) -> None:
    repository_scripts = {
        "check_import_resolution",
        "notebook_provenance",
        "sanitize_notebook_paths",
        "strip_empty_cell_tags",
    }
    assert not scanned_imports & repository_scripts


# -----------------------------------------------------------------------------
# 分类不变量
# -----------------------------------------------------------------------------


def test_every_image_override_targets_a_valid_image() -> None:
    """``IMAGE_OVERRIDES`` 中的每个包都必须映射到已识别的镜像 ID。"""
    invalid = {pkg: img for pkg, img in IMAGE_OVERRIDES.items() if img not in VALID_IMAGES}
    assert not invalid, f"packages mapped to unknown images: {invalid}"


def test_okx_sdk_is_classified_in_reader_image(classified) -> None:
    assert "okx" in classified["ml4t"]


def test_every_override_target_appears_in_at_least_one_source_file(scanned_imports) -> None:
    """清理无效项：``IMAGE_OVERRIDES`` 中的包必须至少在一处源码中被导入。

    如果代码已不再使用该包，对应分类项就是陈旧配置。
    """
    stale = set(IMAGE_OVERRIDES) - scanned_imports
    assert not stale, (
        f"IMAGE_OVERRIDES entries no longer imported anywhere: {sorted(stale)} — "
        "remove them from envs/scan_imports.py"
    )


def test_classify_groups_partition_the_scanned_set(classified, scanned_imports) -> None:
    """所有镜像分组的并集必须等于扫描结果，不能留下未分类的包。"""
    union: set[str] = set()
    for bucket in classified.values():
        union |= bucket
    assert union == scanned_imports


# -----------------------------------------------------------------------------
# 核心检查：当前镜像中的每个预期 import 都能成功解析
# -----------------------------------------------------------------------------


def test_every_expected_import_resolves_in_current_image(classified) -> None:
    """逐一导入扫描器归入当前镜像的所有包。

    镜像 ID 来自 ``$ML4T_IMAGE``，默认值为 ``ml4t``。每个 Docker entrypoint
    都应设置该变量；本地运行 pytest 时使用默认值。
    """
    image = os.environ.get("ML4T_IMAGE", _DEFAULT_IMAGE)
    expected = sorted(classified[image])

    failures: list[tuple[str, str]] = []
    for pkg in expected:
        ok, err = try_import(pkg)
        if not ok:
            failures.append((pkg, err))

    if failures:
        lines = "\n".join(f"  {pkg}: {err[:120]}" for pkg, err in failures)
        pytest.fail(
            f"{len(failures)} of {len(expected)} expected imports failed in "
            f"image={image!r}:\n{lines}"
        )


# -----------------------------------------------------------------------------
# 冒烟检查：仓库提供的项目内部包也必须能够导入
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [
        "utils.paths",
        "utils.modeling",
        "data",
        "case_studies.utils.analytics",
        "case_studies.utils.signals",
        "case_studies.utils.allocation",
        "case_studies.utils.registry.metrics",
    ],
)
def test_first_party_modules_import(module: str) -> None:
    """项目内部包必须正常加载，用于防止重构破坏 ``data/*`` 或 ``case_studies/*`` 包树。"""
    ok, err = try_import(module)
    assert ok, f"first-party import failed: {module}: {err[:200]}"
