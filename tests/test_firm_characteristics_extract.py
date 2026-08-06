"""测试公司特征压缩包处理逻辑。

Chen-Pelger-Zhu 发布的压缩包会把内容包在单一顶层 ``data/`` 或 ``datasets/`` 目录中；
若压缩包在 macOS 上生成，还会包含 ``__MACOSX`` resource fork 与 ``.DS_Store`` 文件。
``extract_zip`` 负责展平这一结构。若规则不一致，``.npz`` 会静默落到错误目录层级，
随后被 ``verify_files`` 报告为“缺失”，这正是公司特征端到端修复所解决的问题。
以下合成 zip 测试无需下载约 1.5 GB 的真实数据，即可固定展平规则。
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from data.equities.firm_characteristics.download import EXPECTED_FILES, extract_zip


def _make_zip(zip_path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for arcname, content in entries.items():
            zf.writestr(arcname, content)


def test_extract_zip_strips_datasets_wrapper(tmp_path):
    """移除 ``datasets/`` wrapper，使文件直接写入目标目录。"""
    zip_path = tmp_path / "datasets.zip"
    _make_zip(
        zip_path,
        {
            "datasets/RetChar.csv": b"Date,RET\n20000101,0.01\n",
            "datasets/char/Char_train.npz": b"fake-npz",
            "datasets/macro/macro_test.npz": b"fake-npz",
        },
    )
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    assert extract_zip(zip_path, extract_dir) is True
    assert (extract_dir / "RetChar.csv").exists()
    assert (extract_dir / "char" / "Char_train.npz").exists()
    assert (extract_dir / "macro" / "macro_test.npz").exists()
    # wrapper 目录本身不得保留
    assert not (extract_dir / "datasets").exists()


def test_extract_zip_strips_data_wrapper(tmp_path):
    """备用 ``data/`` wrapper 应按同一规则移除。"""
    zip_path = tmp_path / "data.zip"
    _make_zip(zip_path, {"data/char/Char_valid.npz": b"x"})
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    assert extract_zip(zip_path, extract_dir) is True
    assert (extract_dir / "char" / "Char_valid.npz").exists()
    assert not (extract_dir / "data").exists()


def test_extract_zip_skips_macos_cruft(tmp_path):
    """删除 ``__MACOSX`` resource fork 与 ``.DS_Store`` 文件。"""
    zip_path = tmp_path / "datasets.zip"
    _make_zip(
        zip_path,
        {
            "datasets/RetChar.csv": b"data",
            "datasets/.DS_Store": b"junk",
            "__MACOSX/datasets/._RetChar.csv": b"resource-fork",
        },
    )
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    assert extract_zip(zip_path, extract_dir) is True
    assert (extract_dir / "RetChar.csv").exists()
    assert not (extract_dir / ".DS_Store").exists()
    assert not (extract_dir / "__MACOSX").exists()
    # resource fork 文件不得以任何名称泄漏到输出目录
    assert not any(p.name == "._RetChar.csv" for p in extract_dir.rglob("*"))


def test_extract_zip_cleans_temp_dir(tmp_path):
    """处理结束后删除中间临时目录 ``_temp_extract``。"""
    zip_path = tmp_path / "datasets.zip"
    _make_zip(zip_path, {"datasets/RetChar.csv": b"data"})
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    extract_zip(zip_path, extract_dir)
    assert not (extract_dir / "_temp_extract").exists()


def test_extract_zip_returns_false_on_bad_archive(tmp_path):
    """损坏压缩包应稳妥失败：返回 ``False``，不抛出异常。"""
    bad = tmp_path / "broken.zip"
    bad.write_bytes(b"not a real zip")
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()
    assert extract_zip(bad, extract_dir) is False


def test_expected_files_manifest_is_sane():
    """发布数据应在 RetChar、Macro、char、macro 与 RF 下共包含 11 个文件。"""
    assert len(EXPECTED_FILES) == 11
    assert "RetChar.csv" in EXPECTED_FILES
    assert all(size > 0 for size in EXPECTED_FILES.values())
    # 三个切分系列都应分别包含 train、valid 与 test 文件
    for prefix in ("char/", "macro/", "RF/"):
        assert sum(1 for k in EXPECTED_FILES if k.startswith(prefix)) == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
