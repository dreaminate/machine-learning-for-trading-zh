"""用于定义产物身份的 Parquet 编码必须固定，使写入字节保持稳定。

Registry 中的训练身份会对这些文件的*字节*计算摘要：`utils/modeling.py::_sha256_file`
会把结果写入 `computation.feature_artifacts` 和 `computation.input_data_spec.artifacts`，二者都位于经过哈希的 `computation` 块中。即使数据相同，若两个文件使用不同的压缩编解码器或行组大小写入，计算出的哈希也会不同；因此，若 polars 升级改变了默认设置，每个读取该产物的运行都会产生不同的 `training_hash`——缓存运行将无法匹配，参数扫描会重新拟合所有内容，却没有任何数值变化能说明原因。

使用相同设置反复写入会得到稳定的字节，因此只有设置变化或库升级时才会触发问题。这些测试会在问题发生当天捕捉它，而不是等到 registry 中同一项工作出现两个身份时才发现。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from case_studies.utils.artifact_digest import _PARQUET_WRITE_SETTINGS, value_digest, write_artifact

# 2026-09-03 基于 polars 1.41.1 记录。这里若发生变化，表示编码方式变了：检查
# `_PARQUET_WRITE_SETTINGS` 是否仍列出了写入器实际使用的设置；若字节
# 确实发生变化，此后重新写入的每个特征和标签产物都会获得新的
# `training_hash`。确认编码和字节是否确实变化前，不要重新记录。
PINNED_SHA256 = "29e7559707131249e0856c536f1152d9933e08329e532b2b886eb75ee260185a"


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC"] * 100,
            "timestamp": list(range(300)),
            "value": [i / 7 for i in range(300)],
        }
    )


def _written(tmp_path: Path, name: str = "artifact.parquet") -> Path:
    path = tmp_path / name
    write_artifact(_frame(), path, keys=("symbol", "timestamp"), written_by="test")
    return path


def test_the_bytes_a_fixed_frame_produces_are_the_recorded_ones(tmp_path: Path) -> None:
    assert hashlib.sha256(_written(tmp_path).read_bytes()).hexdigest() == PINNED_SHA256


def test_the_settings_are_stated_rather_than_inherited(tmp_path: Path) -> None:
    """明确写出 polars 自身的默认设置今天不会改变任何内容，并可防止默认值日后发生变化。"""
    library_default = tmp_path / "default.parquet"
    _frame().write_parquet(library_default)

    assert _written(tmp_path).read_bytes() == library_default.read_bytes()


def test_the_encoding_is_what_the_byte_digest_is_sensitive_to(tmp_path: Path) -> None:
    """这里固定的是这种失效：值相同，编解码器不同，文件摘要也不同。

    三种文件的 `value_digest` 结果相同，因此它适合作为新版本的身份标识；在该身份版本出现之前，必须固定字节摘要所依赖的编码方式。
    """
    frame = _frame()
    paths = {}
    for name, kwargs in {
        "default": {},
        "lz4": {"compression": "lz4"},
        "row_groups": {"row_group_size": 50},
    }.items():
        path = tmp_path / f"{name}.parquet"
        frame.write_parquet(path, **kwargs)
        paths[name] = path

    digests = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    assert len(set(digests.values())) == 3

    values = {name: value_digest(pl.read_parquet(path)) for name, path in paths.items()}
    assert len(set(values.values())) == 1


def test_the_settings_map_names_only_parameters_the_writer_accepts() -> None:
    import inspect

    accepted = set(inspect.signature(pl.DataFrame.write_parquet).parameters)
    assert set(_PARQUET_WRITE_SETTINGS) <= accepted


def test_the_chunk_layout_a_frame_arrives_in_does_not_move_the_bytes(tmp_path: Path) -> None:
    """`row_group_size` 保持为库自身的默认值，因此这里是测量结果，而非假设。

    设置一个具体值会改变写入器今天输出的内容，并为每个读取这些产物的训练运行重新生成 key——这正是该固定值要避免的影响。因此，问题在于默认设置是否受数据布局影响。答案是否定的：由三个分块组成的 frame 与重新合并分块后的自身写出相同的字节。这里记录了这一点；如果未来的 polars 使布局产生影响，问题会以测试失败的形式出现，而不是让同一项工作出现两个身份。
    """
    frame = _frame()
    chunked = pl.concat([frame[:100], frame[100:200], frame[200:]], rechunk=False)
    assert chunked.n_chunks() > 1 and frame.rechunk().n_chunks() == 1

    single = tmp_path / "single.parquet"
    multi = tmp_path / "multi.parquet"
    write_artifact(frame.rechunk(), single, keys=("symbol", "timestamp"), written_by="test")
    write_artifact(chunked, multi, keys=("symbol", "timestamp"), written_by="test")

    assert single.read_bytes() == multi.read_bytes()
    assert hashlib.sha256(multi.read_bytes()).hexdigest() == PINNED_SHA256
