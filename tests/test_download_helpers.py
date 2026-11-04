"""测试 ``utils/downloading.py`` 的共用下载基础设施。

这些测试速度快、结果确定且不访问网络。它们固定每个 ``data/**/download.py`` 脚本在
路径解析和输出放置方面依赖的契约，也是 #361 类问题出现的层级：

- 下载器必须写入选定的数据根目录（``--data-path`` 或 ``ML4T_DATA_PATH``），
  不能无条件写入 ``<repo>/data``，否则会出现只读或目录错误；
- ``--config`` 与 ``--data-path`` 中的 ``~`` 必须展开；
- ``atomic_write_parquet`` 必须落盘完整文件，且不能残留 ``.tmp`` 文件。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from utils.downloading import (
    atomic_write_parquet,
    create_base_parser,
    flatten_group_values,
    load_section,
    resolve_data_dir,
    resolve_storage_path,
)

# ---------------------------------------------------------------------------
# resolve_data_dir：优先级与路径展开
# ---------------------------------------------------------------------------


def test_resolve_data_dir_cli_arg_wins_over_env(tmp_path, monkeypatch):
    """显式 ``--data-path`` 的优先级必须高于 ``ML4T_DATA_PATH``。

    该契约保证下载器写入读者指定的位置，也是 #361 只读挂载修正的基础。
    """
    cli = tmp_path / "cli_root"
    monkeypatch.setenv("ML4T_DATA_PATH", str(tmp_path / "env_root"))
    resolved = resolve_data_dir(cli)
    assert resolved == cli.resolve()


def test_resolve_data_dir_expands_user(monkeypatch, tmp_path):
    """CLI 路径以 ``~`` 开头时必须展开，不能按字面值处理。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    resolved = resolve_data_dir(Path("~/some_data"))
    assert resolved == (tmp_path / "some_data").resolve()
    assert "~" not in str(resolved)


# ---------------------------------------------------------------------------
# resolve_storage_path：ETF 输出目录错误背后的具体机制
# ---------------------------------------------------------------------------


def test_resolve_storage_path_relative_joins_data_root(tmp_path):
    """配置中的相对路径应拼接到选定的数据根目录下。"""
    root = tmp_path / "data_root"
    resolved = resolve_storage_path(root, "etfs/market", "etfs")
    assert resolved == root / "etfs/market"


def test_resolve_storage_path_absolute_is_preserved(tmp_path):
    """配置中的绝对路径应原样保留，不重新挂到数据根目录下。"""
    absolute = tmp_path / "elsewhere" / "etfs"
    resolved = resolve_storage_path(tmp_path / "data_root", str(absolute), "etfs")
    assert resolved == absolute


def test_resolve_storage_path_falls_back_when_unconfigured(tmp_path):
    """未配置路径时，使用数据根目录下的回退路径。"""
    root = tmp_path / "data_root"
    assert resolve_storage_path(root, None, "etfs") == root / "etfs"


def test_resolve_storage_path_expands_user(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    resolved = resolve_storage_path(tmp_path / "data_root", "~/abs_etfs", "etfs")
    assert resolved == (tmp_path / "abs_etfs")


# ---------------------------------------------------------------------------
# load_section：ETF、crypto 与 FX 下载器共用的 YAML 配置块读取器
# ---------------------------------------------------------------------------


def test_load_section_reads_named_section(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("etfs:\n  storage_path: etfs/market\n  start: '2010-01-01'\n")
    section = load_section(cfg, "etfs")
    assert section == {"storage_path": "etfs/market", "start": "2010-01-01"}


def test_load_section_missing_section_returns_empty(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("etfs:\n  storage_path: etfs/market\n")
    assert load_section(cfg, "nonexistent") == {}


def test_load_section_expands_user(tmp_path, monkeypatch):
    """``load_section`` 必须展开 ``~``，确保 ``--config ~/foo.yaml`` 可用。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("etfs:\n  storage_path: etfs/market\n")
    section = load_section("~/config.yaml", "etfs")
    assert section == {"storage_path": "etfs/market"}


# ---------------------------------------------------------------------------
# flatten_group_values：展开分组后的标的或货币对
# ---------------------------------------------------------------------------


def test_flatten_group_values_dedups_and_preserves_order():
    groups = {
        "large_cap": {"symbols": ["SPY", "QQQ", "SPY"]},
        "bonds": {"symbols": ["TLT", "QQQ"]},
        "not_a_dict": ["ignored"],
    }
    assert flatten_group_values(groups, "symbols") == ["SPY", "QQQ", "TLT"]


def test_flatten_group_values_empty():
    assert flatten_group_values({}, "symbols") == []


# ---------------------------------------------------------------------------
# atomic_write_parquet：完整写入且不残留临时文件
# ---------------------------------------------------------------------------


def test_atomic_write_parquet_writes_and_roundtrips(tmp_path):
    df = pl.DataFrame({"symbol": ["AAA", "BBB"], "timestamp": [1, 2]})
    out = tmp_path / "nested" / "dir" / "data.parquet"
    atomic_write_parquet(df, out)

    assert out.exists()  # 自动创建父目录
    assert pl.read_parquet(out).equals(df)
    # 不残留临时文件
    assert not (out.parent / f".{out.name}.tmp").exists()
    assert list(out.parent.glob(".*.tmp")) == []


# ---------------------------------------------------------------------------
# create_base_parser：标准下载 CLI 参数
# ---------------------------------------------------------------------------


def test_create_base_parser_has_standard_flags(tmp_path):
    parser = create_base_parser("test")
    args = parser.parse_args(["--data-path", str(tmp_path), "--dry-run", "--force", "--verbose"])
    assert args.data_path == tmp_path
    assert args.dry_run is True
    assert args.force is True
    assert args.verbose is True


def test_create_base_parser_defaults(tmp_path):
    parser = create_base_parser("test")
    args = parser.parse_args([])
    assert args.data_path is None
    assert args.dry_run is False
    assert args.force is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
