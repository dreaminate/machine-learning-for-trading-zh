"""测试下载脚本 registry 的 coverage ratchet。

``download_all.py`` 通过 shell 调用 ``DOWNLOAD_SCRIPTS`` 中登记的路径进行分发。
如果下载器重命名或移动后未更新映射，运行时会静默退化为 "Script not found"，CI
通常无法发现，直到读者实际执行。以下测试双向保证映射与磁盘脚本同步；新增
``download.py`` 却未登记时立即失败，防止后续发布更多数据集时覆盖率退化。
"""

from __future__ import annotations

from pathlib import Path

import pytest

import data.download_all as da

DATA_DIR = Path(da.__file__).parent

# 读者通过 ``download_all.py --free-only`` 获取的免费数据集，无需 API key 或只需
# 免费 key。该列表是 SSOT：下方 registry ratchet 固定这些脚本必须随仓库发布，
# ``tests/test_download_coverage.py``（阶段 4）则保证每个脚本都有在线漂移冒烟测试。
# 新增免费数据集必须同时具备 registry 条目和外部漂移测试。
FREE_TIER_SCRIPTS = (
    "etfs/market/download.py",
    "crypto/market/download.py",
    "prediction_markets/download.py",
    "futures/positioning/cot_download.py",
    "factors/ff_download.py",
    "factors/aqr_download.py",
    "equities/firm_characteristics/download.py",
    "macro/download.py",
    "fx/market/download.py",
)


def _discovered_download_scripts() -> set[str]:
    """返回磁盘上的全部下载脚本，路径相对于 ``data/``。"""
    found = set(DATA_DIR.glob("**/download.py")) | set(DATA_DIR.glob("**/*_download.py"))
    return {str(p.relative_to(DATA_DIR)) for p in found}


@pytest.mark.parametrize("script_name,relative_path", sorted(da.DOWNLOAD_SCRIPTS.items()))
def test_registered_script_exists(script_name, relative_path):
    """``DOWNLOAD_SCRIPTS`` 中的每个条目都必须对应真实文件。"""
    assert (DATA_DIR / relative_path).is_file(), (
        f"DOWNLOAD_SCRIPTS['{script_name}'] -> {relative_path} does not exist; "
        "a downloader was renamed/moved without updating download_all.py"
    )


def test_every_download_script_is_registered():
    """Coverage ratchet：任何下载脚本都不能游离于 registry 之外。"""
    registered = set(da.DOWNLOAD_SCRIPTS.values())
    discovered = _discovered_download_scripts()
    unregistered = discovered - registered
    assert not unregistered, (
        f"download scripts present on disk but missing from DOWNLOAD_SCRIPTS: "
        f"{sorted(unregistered)} — wire them into download_all.py (or rename)."
    )


def test_free_tier_scripts_present():
    """``download_all.py --free-only`` 提供的全部免费数据集脚本都必须随仓库发布。"""
    missing = [p for p in FREE_TIER_SCRIPTS if not (DATA_DIR / p).is_file()]
    assert not missing, f"free-tier download scripts missing: {missing}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
