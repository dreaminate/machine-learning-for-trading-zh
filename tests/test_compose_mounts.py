"""阶段 2a：固定 compose 挂载契约，防止 #361 回归。

#361 的容器内免费数据下载问题源于 ``docker-compose.yml`` 把读者的数据目录以只读
模式（``:ro``）挂载。下载器一旦尝试写入 ``/data``，就会报
``Read-only file system``。阶段 2b 的容器冒烟测试 ``container-smoke.yml`` 能做
端到端检查，但完整拉取 12 GB 镜像不适合在每个 PR 中运行。

本测试以静态方式在毫秒内固定修正后的 compose 契约：数据卷必须可写，且
``ML4T_DATA_PATH`` 必须指向该挂载点。测试不需要 Docker 或网络，只解析 compose
文件。如果挂载被改回 ``:ro``，或 ``ML4T_DATA_PATH`` 被指向别处，对应 PR 会立即
失败，而不是数周后才在读者终端中暴露。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"

# 读者实际运行下载流程的服务。仅用于 benchmark 或数据库的服务不会挂载可写
# ``/data``，不在本测试范围内。
_WRITE_SERVICES = ("ml4t", "ml4t-gpu")


def _load_compose() -> dict:
    # SafeLoader 会解析 YAML anchor、alias 与 ``<<`` 合并键，因此各服务字典已包含
    # 合并后的 ``x-common`` volumes 和 environment。
    return yaml.safe_load(COMPOSE_FILE.read_text())


# 匹配容器目标 ``/data`` 及可选的尾部 mode。正则锚定字符串末尾，避免把自身含有
# ``:`` 的插值来源（如 ``${ML4T_DATA_PATH:-./data}``）误判为目标或 mode。
_DATA_MOUNT_RE = re.compile(r":(?P<target>/data)(?::(?P<mode>[a-zA-Z]+))?$")


def _data_mounts(service: dict) -> list[tuple[str, str]]:
    """返回容器目标为 ``/data`` 的全部挂载，格式为 ``(volume_string, mode)``。

    挂载项未显式提供 rw/ro 后缀时，``mode`` 为 ``""``。
    """
    mounts = []
    for vol in service.get("volumes", []):
        if not isinstance(vol, str):
            continue  # 此处 /data 不使用长格式挂载
        m = _DATA_MOUNT_RE.search(vol)
        if m:
            mounts.append((vol, m.group("mode") or ""))
    return mounts


def test_compose_file_exists():
    assert COMPOSE_FILE.exists(), f"missing {COMPOSE_FILE}"


@pytest.mark.parametrize("service_name", _WRITE_SERVICES)
def test_data_mount_is_writable(service_name):
    """读者的 ``/data`` 挂载必须可读写，这是 #361 的修正契约。"""
    compose = _load_compose()
    service = compose["services"][service_name]
    mounts = _data_mounts(service)
    assert mounts, f"{service_name}: no /data volume mount found"
    for vol, mode in mounts:
        assert mode != "ro", (
            f"{service_name}: /data is mounted read-only ('{vol}') — this is the "
            f"#361 bug; the in-container download workflow cannot write to /data"
        )
        assert mode == "rw", (
            f"{service_name}: /data mount '{vol}' must be explicitly ':rw' so the "
            f"download workflow can populate it"
        )


@pytest.mark.parametrize("service_name", _WRITE_SERVICES)
def test_data_path_env_points_at_mount(service_name):
    """容器内的 ``ML4T_DATA_PATH`` 必须等于 ``/data`` 挂载目标。

    所有下载器都通过 ``ML4T_DATA_PATH`` 解析输出根目录。如果该值不指向可写挂载，
    文件会写到宿主机挂载不可见的位置，重现 ETF 输出目录错误一类问题。
    """
    compose = _load_compose()
    env = compose["services"][service_name].get("environment", [])
    # 该 compose 文件以 "KEY=VALUE" 字符串列表表示 environment
    env_map = {}
    for item in env:
        if isinstance(item, str) and "=" in item:
            key, _, value = item.partition("=")
            env_map[key] = value
    assert env_map.get("ML4T_DATA_PATH") == "/data", (
        f"{service_name}: ML4T_DATA_PATH is {env_map.get('ML4T_DATA_PATH')!r}, "
        f"expected '/data' (the writable mount target)"
    )


def test_no_service_mounts_data_readonly():
    """防御性检查：任何服务都不得重新引入只读 ``/data`` 挂载。"""
    compose = _load_compose()
    offenders = []
    for name, service in compose.get("services", {}).items():
        if not isinstance(service, dict):
            continue
        for vol, mode in _data_mounts(service):
            if mode == "ro":
                offenders.append(f"{name} -> {vol}")
    assert not offenders, f"read-only /data mount(s) found: {offenders}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
