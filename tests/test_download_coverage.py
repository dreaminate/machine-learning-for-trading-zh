"""阶段 4：coverage ratchet，确保每个免费数据集都有在线漂移冒烟测试。

阶段 1 保证 ``download_all.py`` 的 registry 与磁盘脚本同步，阶段 3 为每个免费数据源
增加在线外部漂移测试。本文件把两者连接起来，防止后续新增数据集时覆盖率退化：新发布
的免费数据集必须同时进入免费层清单（阶段 1）并提供漂移测试（阶段 3），否则新增它的
PR 会在 CI 中失败。

测试确定且不访问网络，只检查测试模块和下载 registry，因此可在每个 PR 的快速
``test-unit`` job 中运行。
"""

from __future__ import annotations

import tests.test_external_drift as drift
from tests.test_download_scripts_registry import DATA_DIR, FREE_TIER_SCRIPTS

# 将每个免费层下载脚本（阶段 1 的 SSOT）映射到 ``tests/test_external_drift.py`` 中
# 对应的漂移源键。该映射必须与 FREE_TIER_SCRIPTS 同步；发生偏离时下方测试会明确失败。
FREE_SCRIPT_TO_DRIFT_SOURCE = {
    "etfs/market/download.py": "etf",
    "crypto/market/download.py": "crypto",
    "prediction_markets/download.py": "prediction_markets",
    "futures/positioning/cot_download.py": "cot",
    "factors/ff_download.py": "fama_french",
    "factors/aqr_download.py": "aqr",
    "equities/firm_characteristics/download.py": "firm_characteristics",
    "macro/download.py": "fred",
    "fx/market/download.py": "fx",
}


def _drift_test_names() -> set[str]:
    return {
        name for name in dir(drift) if name.startswith("test_") and callable(getattr(drift, name))
    }


def test_every_free_script_is_mapped_to_a_drift_source():
    """新增免费数据集必须声明对应漂移源后才能发布。

    后续向 ``FREE_TIER_SCRIPTS`` 添加免费数据集时，本测试会持续失败，直到在此完成
    映射；下方检查还会进一步要求 ``DRIFT_SOURCES`` 条目和漂移测试。
    """
    mapped = set(FREE_SCRIPT_TO_DRIFT_SOURCE)
    free = set(FREE_TIER_SCRIPTS)
    unmapped = free - mapped
    assert not unmapped, (
        f"free-tier download scripts with no drift-source mapping: {sorted(unmapped)} — "
        f"add them to FREE_SCRIPT_TO_DRIFT_SOURCE and give each a drift test."
    )
    stale = mapped - free
    assert not stale, (
        f"drift-source mappings for scripts no longer in FREE_TIER_SCRIPTS: {sorted(stale)} — "
        f"remove them (the dataset was dropped or renamed)."
    )


def test_mapped_scripts_exist_on_disk():
    """每个已映射的免费脚本都必须对应真实文件，用于捕获重命名。"""
    missing = [rel for rel in FREE_SCRIPT_TO_DRIFT_SOURCE if not (DATA_DIR / rel).is_file()]
    assert not missing, f"mapped free-tier scripts missing on disk: {missing}"


def test_drift_sources_match_mapping():
    """``DRIFT_SOURCES`` 与免费脚本映射必须双向一致。"""
    declared = set(drift.DRIFT_SOURCES)
    mapped = set(FREE_SCRIPT_TO_DRIFT_SOURCE.values())
    assert declared == mapped, (
        f"DRIFT_SOURCES {sorted(declared)} != mapped free sources {sorted(mapped)} — "
        f"a source is declared without a script mapping (or vice versa)."
    )


def test_every_drift_source_has_a_test():
    """每个已声明漂移源都必须有对应的 ``test_<source>*`` 函数。"""
    names = _drift_test_names()
    for source in drift.DRIFT_SOURCES:
        assert any(n.startswith(f"test_{source}") for n in names), (
            f"drift source '{source}' has no test_{source}* function in "
            f"tests/test_external_drift.py — declared but not smoke-tested."
        )


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
