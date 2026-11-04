"""为案例流程各阶段传递的制品计算值摘要。

基于内容计算摘要，可让制品在写入时自带说明：``<artifact>.digest.json`` sidecar
记录写入内容，其 ``inputs`` 字段记录构建该制品所依据的其他制品摘要。

它只是记录，并不会传递依赖。目前下游尚未读取这些 sidecar——第 02 阶段会写入，
后续链路到此为止——因此上游值的变化尚不会反映到任何后续制品的摘要中。另请注意，
模型运行会单独固定输入文件的字节内容：``training_input_identity`` 直接对标签、
特征和设置文件计算哈希，而不经过 sidecar。

摘要针对内容而非文件字节：行顺序变化和 parquet 元数据变化不会改变摘要，
任何值变化则会改变摘要。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from .registry.specs import canonical_json, compute_hash

DIGEST_LENGTH = 16

# 所有定义身份的制品均使用此 parquet 编码写入。
#
# 注册表中的训练身份会对这些文件的*字节*计算摘要：`utils/modeling.py` 的
# `_sha256_file` 生成 `computation.feature_artifacts` 和
# `computation.input_data_spec.artifacts`，二者都位于参与哈希的 `computation` 块中。
# 因此，即使两个文件的数据完全相同，只要压缩编码或行组大小不同，其摘要就会不同。
# 若 polars 升级改变默认值，每个读取该制品的运行都会得到不同的 `training_hash`：
# 缓存运行不再匹配，扫描将重新拟合所有内容，但没有任何数字变化能说明原因。
#
# 这里显式写出了 polars 1.41.1 自身的默认值。已验证即使不传入这些设置，写出的
# 字节也完全相同；因此当前显式声明不改变任何内容，同时可避免未来默认值变化影响编码。
# `tests/test_artifact_digest_encoding.py` 记录固定数据框在这些设置下生成的字节，
# 使变化通过测试失败显现，而不是让注册表悄然为同一工作产生两个身份。
_PARQUET_WRITE_SETTINGS: dict[str, Any] = {
    "compression": "zstd",
    "compression_level": None,
    "statistics": True,
    "row_group_size": None,
    "data_page_size": None,
}


def value_digest(df: pl.DataFrame, columns: Sequence[str] | None = None) -> str:
    """返回 *df* 在 *columns* 指定列上的内容摘要（默认：全部列）。

    先按列名排序计算每行的哈希，再对哈希值排序，因此结果不受行顺序或列顺序影响，
    只取决于列集合及其值。
    """
    cols = sorted(df.columns if columns is None else columns)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns not in frame: {missing}")
    row_hashes = df.select(cols).hash_rows().sort().to_numpy().tobytes()
    content = canonical_json(
        {"columns": cols, "rows": hashlib.sha256(row_hashes).hexdigest()},
    )
    return compute_hash(content, length=DIGEST_LENGTH)


PREDICTION_LABEL_COLUMN = "label"


def published_prediction_digest(df: pl.DataFrame) -> str:
    """返回已发布预测数据框的内容摘要，不包括其标签列。

    已发布数据框会注明它是按哪个标签生成的，使覆盖检查能够判断适用哪项声明。该列描述的是
    数据框*本身*：它是常量，注册表已经在预测集所属的训练运行中保存了相同值。因此，
    该列不参与数据框的内容身份，正如它也被排除在 `computation` 之外。

    排除该列，才能让写入这一列不产生额外代价。完整数据框的 `value_digest` 会记录在
    `prediction_coverage.artifact_digest` 中，并在每次完整性检查时与文件摘要重新核对；
    因而若向数据框新增一列，所有已登记预测集都会无法通过自身摘要检查，重新登记时也会
    抛出 "immutable prediction artifact conflict"。不含该列的数据框，无论在该列
    加入前还是加入后写入，摘要都相同，因此整批已记录摘要仍然有效，不会有结果无法续接。
    """
    columns = [c for c in df.columns if c != PREDICTION_LABEL_COLUMN]
    return value_digest(df, columns)


def fold_digests(df: pl.DataFrame, *, fold_column: str = "fold") -> dict[str, str]:
    """为 *df* 中每个折 ID 返回一个内容摘要，并以字符串形式的 ID 作为键。

    折级制品在每次第 04 阶段运行时写入一次，供后续各阶段读取。重要的读取方是验证
    holdout 锁的流程：锁按整个文件的 sha256 固定制品，因此追加 holdout 折——这正是
    第 04 阶段要写入 holdout 折的原因——会改变锁定摘要，重训也会被拒绝。锁实际需要
    知道的范围更窄：它所选用的各折是否仍包含原来的值。每折一个摘要可以回答这一问题；
    整个文件的摘要则不能。

    每折摘要通过 :func:`value_digest` 对该折的行计算，因此当且仅当该折中的值发生变化时，
    它才会变化；与整帧摘要相同，它不受行顺序影响。
    """
    if fold_column not in df.columns:
        raise KeyError(f"fold column {fold_column!r} not in frame: {sorted(df.columns)}")
    return {
        str(fold): value_digest(df.filter(pl.col(fold_column) == fold))
        for fold in sorted(df.get_column(fold_column).unique().to_list())
    }


def _json_ready(value: Any) -> Any:
    """递归地将日期和时间转换为 ISO 字符串，其他内容保持不变。

    折边界以 ``datetime.date`` 或 ``pandas.Timestamp`` 的形式传入，因为生产方持有的
    就是这些类型，而 ``json.dumps`` 不接受它们。在此统一转换，而不要求每个调用方各自
    转为字符串，可使 sidecar 日期保持同一格式；``temporal_artifact_fold_boundaries``
    已能解析这种格式。
    """
    if isinstance(value, Mapping):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "isoformat"):  # pandas.Timestamp 以及其他类似日期的对象
        return str(value.isoformat())
    return value


def digest_sidecar(
    df: pl.DataFrame,
    *,
    keys: Sequence[str],
    written_by: str,
    inputs: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    fold_column: str | None = None,
) -> dict:
    """为 *df* 构建 sidecar 记录，但不写入文件。

    ``metadata`` 保存读取方无法从数据框恢复的生产信息。需要它的字段是
    ``fold_geometry``：sidecar 含有该字段时，``temporal_artifact_fold_boundaries``
    会读取它；若没有，则重新调用 ``generate_cv_splits`` 生成折集合。但该函数只返回
    交叉验证折，不包含其他折，因此若制品含有它未生成的折，该折对所有使用方都不可见。
    数据框会说明有哪些折 ID，却不会说明其边界。

    ``fold_column`` 除整帧摘要外，还会逐折记录摘要；读取该值的使用方见
    :func:`fold_digests`。该选项须显式开启，不会仅因为数据框含有 ``fold`` 列就自动启用：
    锁会依据此记录进行验证，因此哪些制品声明折级身份，应由生产方决定，而非偶然取决于 schema。

    若出现保留键则拒绝，而不进行合并。若调用方能够覆盖 ``digest`` 或 ``n_rows``，
    sidecar 就可能描述一个并非根据其计算得到的文件。
    """
    missing = [k for k in keys if k not in df.columns]
    if missing:
        raise KeyError(f"key columns not in frame: {missing}")
    record = {
        "digest": value_digest(df),
        "n_rows": df.height,
        "columns": sorted(df.columns),
        "keys": list(keys),
        "written_by": written_by,
        "inputs": dict(inputs or {}),
    }
    if fold_column is not None:
        record["fold_digests"] = fold_digests(df, fold_column=fold_column)
    if metadata:
        reserved = sorted(set(metadata) & set(record))
        if reserved:
            raise ValueError(
                f"sidecar metadata may not redefine the record's own fields: {reserved}"
            )
        record.update(_json_ready(dict(metadata)))
    return record


def write_artifact(
    df: pl.DataFrame,
    path: Path | str,
    *,
    keys: Sequence[str],
    written_by: str,
    inputs: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    fold_column: str | None = None,
) -> dict:
    """将 *df* 写为 *path* 对应的 parquet 文件，并在旁边写入其摘要 sidecar。

    返回 sidecar 记录，其中的 ``digest`` 会由下游阶段作为自身 ``inputs`` 的一项传入。
    ``metadata`` 和 ``fold_column`` 会继续传给 :func:`digest_sidecar`。
    """
    path = Path(path)
    record = digest_sidecar(
        df,
        keys=keys,
        written_by=written_by,
        inputs=inputs,
        metadata=metadata,
        fold_column=fold_column,
    )
    # 先序列化记录，再写 parquet。否则，若记录无法序列化，磁盘上会先写入新的 parquet，
    # 旁边却留着上次运行的 sidecar；文件与摘要描述不同数据，而这正是该文件对要避免的情况。
    serialized = json.dumps(record, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, **_PARQUET_WRITE_SETTINGS)
    sidecar_path(path).write_text(serialized)
    return record


def sidecar_path(path: Path | str) -> Path:
    """返回制品路径所对应的 sidecar 路径。"""
    path = Path(path)
    return path.with_suffix(path.suffix + ".digest.json")


def read_digest(path: Path | str) -> dict:
    """读取与制品一同写入的 sidecar 记录。"""
    return json.loads(sidecar_path(path).read_text())
