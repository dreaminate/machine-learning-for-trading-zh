"""折数据准备：每个模型家族共享同一份准备结果。

准备一个折成本较高，而且与将要拟合的模型无关。切分滚动前向窗口、用该折自身的值替换模型生成的
特征列、删除标签缺失的行，以及对训练行抽样，只取决于案例研究、标签、折集合、特征列表和抽样比例。
所有这五项输入相同的模型家族配置都需要完全相同的数组。

本模块创建之前，每个家族都各自维护这套流程的副本，每个配置还会重新执行一次。以 ``etfs`` 为例，
联接后的数据集加载需要 1.9 秒，准备八个折需要 10.1 秒；仅线性模型笔记本就会对每个配置重复这项
耗时 10.1 秒的准备工作，共二十八次，且输出完全相同。各家族之后对数组的处理才有所不同，也是成本较低的部分：
线性模型填补缺失值并标准化为 float64，梯度提升将其转换为 float32，并把缺失值交给 LightGBM。

因此，准备流程拆为两部分。:func:`prepare_raw_folds` 只执行一次耗时高、与家族无关的部分，并将结果
缓存。下方的适配器——:func:`standardized_fold` 和 :func:`gbm_fold`——再基于该结果执行各家族专属、
成本较低的处理。

此处固定数值计算约定，不交给调用方决定。在任何归约计算之前，先将数组设置为 C 连续布局；否则，
相同数值在不同内存布局上的求和可能在末尾位数上不同。此前实现中的 polars 与 pandas 路径，仅因
这一点就使标准化设计矩阵相差 1.4e-11，足以改变由数据推导的超参数，并分叉训练身份。

``FOLD_PREPARATION_VERSION`` 声明本模块的行为。若改动会改变拟合结果，就应提升版本。它代替本文件
字节哈希参与训练身份计算，因此重构、日志和注释不会使已注册结果失效，而真实的准备规则变化会。
``tests/test_folds.py`` 固定了准备数组的摘要；准备过程变化时测试会失败，从而使版本声明可验证，
而不是仅靠记忆维护。
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

__all__ = [
    "FOLD_PREPARATION_VERSION",
    "PREPROCESSING_ID",
    "RawFold",
    "clear_fold_cache",
    "clear_memo",
    "fold_cache_key",
    "fold_set_bytes",
    "folds_built",
    "holds_in_memory",
    "gbm_fold",
    "prepare_gbm_folds_from_mds",
    "iter_raw_folds",
    "prepare_raw_folds",
    "prepare_standardized_folds",
    "split_frames",
    "standardized_fold",
    "training_labels_for_split",
]

# 下方准备流程所遵循的已声明行为。见模块文档。
FOLD_PREPARATION_VERSION = 1

# :func:`standardized_fold` 的已声明行为。进行标准化的家族会记录此字符串。
PREPROCESSING_ID = "median-imputer-standard-scaler/v1"

_CACHE_ENV = "ML4T_FOLD_CACHE"
_DISABLE_ENV = "ML4T_FOLD_CACHE_DISABLED"

# 进程生命周期内保留的已准备折集合，使用 :func:`fold_cache_key` 寻址。
#
# 这样准备成本由每个笔记本承担一次，而不是每个配置承担一次；且所有调用方都会受益，不只是重构后
# 共用一次加载的那一方。最多保留两个条目：笔记本一次处理一个标签；为了响应无人会执行的查找而
# 同时保留当前和上一个之外的折集合，会额外占用数 GB 内存。
_MEMO_LIMIT = 2
_RAW_MEMO: dict[str, list[RawFold]] = {}
_STANDARDIZED_MEMO: dict[str, list[dict[str, Any]]] = {}
_GBM_MEMO: dict[str, list[dict[str, Any]]] = {}

# 每折折集合的持有成本上限为 rows x features x 8 字节。不同案例研究之间的差异超过一个数量级：
# ETFs 的八折为 0.9 GB，us_equities_panel 为 24.5 GB，nasdaq100_microstructure 为 44.1 GB；机器共有
# 125 GB 内存，最多由三个笔记本共享。因此，是否保留整组是策略决策，不是默认值。超过预算时不留存
# 整组，而是逐折准备、使用并释放，运行器的折优先循环本来也如此；低于预算时共享整个集合，各配置
# 不再重复构建。
_MEMO_BUDGET_ENV = "ML4T_FOLD_MEMO_BUDGET_BYTES"
_DEFAULT_MEMO_BUDGET = 8 * 1024**3


def _memoize(store: dict[str, Any], key: str, value: Any) -> Any:
    store[key] = value
    while len(store) > _MEMO_LIMIT:
        store.pop(next(iter(store)))
    return value


def clear_memo() -> None:
    """清除进程内的全部折集合，用于测试或在不同标签之间释放内存。"""
    _RAW_MEMO.clear()
    _STANDARDIZED_MEMO.clear()
    _GBM_MEMO.clear()


# 直接从数据集中构建的折数，不包括从备忘缓存读取或从磁盘加载的折。运行器会报告此数，以便诊断
# 记录本次运行实际执行了多少准备工作，而不是记录请求折的次数；二者现在已经不是同一数字。
_BUILT = 0


def folds_built() -> int:
    """返回本进程已从数据集中准备的折数。"""
    return _BUILT


def memo_budget_bytes() -> int:
    override = os.environ.get(_MEMO_BUDGET_ENV)
    return int(override) if override else _DEFAULT_MEMO_BUDGET


def fold_set_bytes(mds: Any, splits: Sequence[dict[str, Any]]) -> int:
    """在构建折集合前，估算持有该集合所需内存的上限。

    每折训练行都是数据集的子集，因此按每折使用完整数据集行数计算会高估内存；对于内存决策而言，
    这是安全方向，而且可以在构建第一个折之前以较低成本完成估算。

    估算使用已声明的特征精度。若所有数据都按八字节计算，会使声明 `features.storage_dtype: float32`
    的案例研究内存估计翻倍，导致其超过预算，并关闭原本为避免重复准备折集合而启用的备忘缓存。
    """
    height = getattr(getattr(mds, "dataset", None), "height", 0) or 0
    bytes_per_value = 4 if str(getattr(mds, "feature_dtype", "float64")) == "float32" else 8
    return int(height) * len(mds.feature_names) * bytes_per_value * max(1, len(splits))


def holds_in_memory(mds: Any, splits: Sequence[dict[str, Any]]) -> bool:
    """判断此大小的折集合能否留在内存中供后续复用。"""
    return fold_set_bytes(mds, splits) <= memo_budget_bytes()


# ---------------------------------------------------------------------------
# 已准备的折
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawFold:
    """一个滚动前向折：已切片和清理，但尚未按具体模型转换。

    ``X_train`` 和 ``X_val`` 保留缺失值。只有无法处理缺失值的模型家族才需要填补，这不属于通用
    准备流程：LightGBM 会将 NaN 路由到自身的分支；若填入中位数，就会提供它从未要求的替代值。
    """

    fold: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    y_eval: np.ndarray | None
    meta: pl.DataFrame
    dates: np.ndarray
    entities: np.ndarray | None

    @property
    def n_train(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def n_val(self) -> int:
        return int(self.X_val.shape[0])


# ---------------------------------------------------------------------------
# 缓存寻址
# ---------------------------------------------------------------------------


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def fold_cache_key(
    *,
    case_study: str,
    label_col: str,
    eval_label_col: str | None,
    feature_names: Sequence[str],
    splits: Sequence[dict[str, Any]],
    input_lineage: dict[str, Any] | None,
    train_sample_frac: float,
    seed: int,
    design_dtype: str = "float64",
) -> str:
    """按准备过程实际依赖的全部输入，为折集合生成缓存键。

    特意不包含模型、模型家族和超参数：这些输入一致的两个配置必须共享数组，这正是该缓存的目的。

    设计矩阵的浮点类型也是缓存键的一部分。否则，切换精度后的案例研究会读到另一种精度生成的缓存，
    并以未声明的精度拟合，且不会报错。只有精度不是 ``float64`` 时才将其写入键中，因此没有声明
    精度的八个案例研究仍保留原有缓存键；``FOLD_PREPARATION_VERSION`` 仍是统一使其失效的唯一
    显式方式。
    """
    payload = {
        "version": FOLD_PREPARATION_VERSION,
        "case_study": case_study,
        "label_col": label_col,
        "eval_label_col": eval_label_col,
        "feature_names": list(feature_names),
        "splits": [
            {
                "fold": int(split["fold"]),
                "train_start": str(split["train_start"]),
                "train_end": str(split["train_end"]),
                "val_start": str(split.get("val_start", split.get("test_start"))),
                "val_end": str(split.get("val_end", split.get("test_end"))),
            }
            for split in splits
        ],
        "input_lineage": input_lineage,
        "train_sample_frac": float(train_sample_frac),
        "seed": int(seed),
    }
    if design_dtype != "float64":
        payload["design_dtype"] = design_dtype
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()[:16]


def _fold_key(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float,
    seed: int,
) -> str:
    try:
        lineage = mds.input_lineage
    except (AttributeError, ValueError):
        # 手动拼装而非加载的数据集没有来源血缘信息。它仍可在当前进程内为折集合生成地址，但无法与另一个以
        # 相同方式构建的集合区分，因此不会写入磁盘。
        lineage = None
    return fold_cache_key(
        case_study=getattr(mds, "case_study_id", ""),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        feature_names=mds.feature_names,
        splits=splits,
        input_lineage=lineage,
        train_sample_frac=train_sample_frac,
        seed=seed,
        design_dtype=getattr(mds, "feature_dtype", "float64"),
    )


def _cache_root(case_study: str) -> Path | None:
    if os.environ.get(_DISABLE_ENV):
        return None
    override = os.environ.get(_CACHE_ENV)
    if override:
        return Path(override) / case_study
    from utils.paths import get_case_study_dir

    return get_case_study_dir(case_study) / "folds"


def clear_fold_cache(case_study: str) -> int:
    """删除 *case_study* 的所有缓存折集合，并返回删除数量。"""
    root = _cache_root(case_study)
    if root is None or not root.exists():
        return 0
    import shutil

    removed = 0
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            shutil.rmtree(entry)
            removed += 1
    return removed


# ---------------------------------------------------------------------------
# 缓存持久化
# ---------------------------------------------------------------------------


def _fold_paths(directory: Path, fold_id: int) -> dict[str, Path]:
    stem = f"fold_{fold_id:03d}"
    return {
        "design": directory / f"{stem}.npz",
        "train": directory / f"{stem}_train.parquet",
        "val": directory / f"{stem}_val.parquet",
        "meta": directory / f"{stem}_meta.parquet",
    }


def _write_cache(directory: Path, key: str, folds: list[RawFold]) -> None:
    """持久化准备好的折集合；若准备未完成，则不写入。

    只有设计矩阵写入 ``npz``。标签、时间戳和实体标识各自有不同 dtype——例如整数类别、带时区的时间戳、
    字符串标的。列式格式能精确往返保存这些类型；而 numpy 对象数组在不启用 pickle 的情况下根本无法
    重新加载。
    """
    staging = _open_staging(directory)
    records = [_write_fold(staging, raw) for raw in folds]
    _close_staging(staging, directory, key, records)


def _open_staging(directory: Path) -> Path:
    """返回用于写入折集合的干净临时目录。"""
    import shutil

    staging = directory.with_name(f".{directory.name}.partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    return staging


def _write_fold(staging: Path, raw: RawFold) -> dict[str, int]:
    """持久化一个折，并仅返回清单记录它所需的信息。

    返回计数而不是折本身，流式写入器就能在写完每个折后释放它。若从折列表构建清单，整个折集合都
    必须留在内存中，直到最后一折写完；本函数正是为避免这项内存成本而设。
    """
    paths = _fold_paths(staging, raw.fold)
    np.savez(paths["design"], X_train=raw.X_train, X_val=raw.X_val)
    pl.DataFrame({"y": raw.y_train}).write_parquet(paths["train"])
    val = {"y": raw.y_val, "date": raw.dates}
    if raw.y_eval is not None:
        val["y_eval"] = raw.y_eval
    if raw.entities is not None:
        val["entity"] = raw.entities
    pl.DataFrame(val).write_parquet(paths["val"])
    raw.meta.write_parquet(paths["meta"])
    return {"fold": int(raw.fold), "n_train": raw.n_train, "n_val": raw.n_val}


def _close_staging(staging: Path, directory: Path, key: str, records: list[dict[str, int]]) -> None:
    manifest = {
        "key": key,
        "version": FOLD_PREPARATION_VERSION,
        "folds": [record["fold"] for record in records],
        "n_train": {str(record["fold"]): record["n_train"] for record in records},
        "n_val": {str(record["fold"]): record["n_val"] for record in records},
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    # 最后再重命名：读取方要么看到完整折集合，要么完全看不到该目录。
    staging.rename(directory)


def _cached_fold_ids(directory: Path) -> list[int] | None:
    """返回完整缓存条目包含的折 ID；若条目不可用，则返回 ``None``。

    读取任何折之前会先检查所有路径，因此即使调用方逐个读取，结果仍是全有或全无：半写入的条目会
    预先被拒绝，而不会等部分折已交付后才中途失败。
    """
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return None
    if manifest.get("version") != FOLD_PREPARATION_VERSION:
        return None
    fold_ids = [int(fold_id) for fold_id in manifest["folds"]]
    for fold_id in fold_ids:
        if not all(path.exists() for path in _fold_paths(directory, fold_id).values()):
            return None
    return fold_ids


def _read_fold(directory: Path, fold_id: int) -> RawFold:
    paths = _fold_paths(directory, fold_id)
    val = pl.read_parquet(paths["val"])
    with np.load(paths["design"], allow_pickle=False) as design:
        return RawFold(
            fold=fold_id,
            X_train=design["X_train"],
            y_train=pl.read_parquet(paths["train"])["y"].to_numpy(),
            X_val=design["X_val"],
            y_val=val["y"].to_numpy(),
            y_eval=val["y_eval"].to_numpy() if "y_eval" in val.columns else None,
            meta=pl.read_parquet(paths["meta"]),
            dates=val["date"].to_numpy(),
            entities=val["entity"].to_numpy() if "entity" in val.columns else None,
        )


def _read_cache(directory: Path) -> list[RawFold] | None:
    fold_ids = _cached_fold_ids(directory)
    if fold_ids is None:
        return None
    return [_read_fold(directory, fold_id) for fold_id in fold_ids]


# ---------------------------------------------------------------------------
# 数据准备
# ---------------------------------------------------------------------------


def _boundary(dtype: pl.DataType, value: Any) -> pl.Expr:
    import datetime

    raw = str(value)
    if dtype == pl.Date:
        return pl.lit(datetime.date.fromisoformat(raw[:10]))
    if dtype.base_type() == pl.Datetime:
        try:
            parsed = datetime.datetime.fromisoformat(raw)
        except ValueError:
            parsed = datetime.datetime.fromisoformat(f"{raw[:10]}T00:00:00")
        return pl.lit(parsed).cast(dtype)
    return pl.lit(value).cast(dtype)


def _contiguous(array: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
    """固定 dtype 和内存布局，使这些数值的归约结果不受计算路径影响。

    numpy 的成对求和按数组内存顺序遍历，因此相同值在 C 连续和 F 连续副本上的均值、标准差末尾位数
    可能不同。在此固定布局，可以避免下游由数据推导的超参数依赖数组恰好如何构建。
    """
    return np.ascontiguousarray(array, dtype=dtype)


def split_frames(mds: Any, split: dict[str, Any]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """返回一个折的训练行和验证行，尚未将任何内容转换为数组。

    这里是折内行集合的唯一实现。无论是设计矩阵、标签，还是由标签推导的超参数，凡是需要知道该
    集合的部分都必须经由此处获取；否则，两个独立实现只能碰巧一致。过去 GBM runner 会用 pandas
    重新筛选训练行，再据此计算 Huber 阈值；两种筛选方式起初一致，后来发生偏差，导致一个已声明
    配置对应了两套训练身份。
    """
    dataset: pl.DataFrame = mds.dataset
    if not isinstance(dataset, pl.DataFrame):
        raise TypeError("fold preparation requires a polars dataset")

    fold_id = int(split["fold"])
    date_col = mds.date_col
    label_col = mds.label_col
    date_dtype = dataset.schema[date_col]
    val_start = split.get("val_start", split.get("test_start"))
    val_end = split.get("val_end", split.get("test_end"))

    train_df = dataset.filter(
        (pl.col(date_col) >= _boundary(date_dtype, split["train_start"]))
        & (pl.col(date_col) <= _boundary(date_dtype, split["train_end"]))
    )
    val_df = dataset.filter(
        (pl.col(date_col) >= _boundary(date_dtype, val_start))
        & (pl.col(date_col) <= _boundary(date_dtype, val_end))
    )
    if train_df.height == 0 or val_df.height == 0:
        raise ValueError(f"fold {fold_id} is empty (train={train_df.height}, val={val_df.height})")

    has_temporal = (
        mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names
    )
    if has_temporal:
        from utils.modeling import fold_temporal_frame

        fold_temporal = fold_temporal_frame(
            mds.temporal_by_fold,
            fold_id,
            temporal_keys=mds.temporal_keys,
            schema=train_df.schema,
        )
        train_df = train_df.drop(mds.temporal_feature_names).join(
            fold_temporal, on=list(mds.temporal_keys), how="left"
        )
        val_df = val_df.drop(mds.temporal_feature_names).join(
            fold_temporal, on=list(mds.temporal_keys), how="left"
        )

    label_present = pl.col(label_col).is_not_null()
    if dataset.schema[label_col] in {pl.Float32, pl.Float64}:
        label_present = label_present & pl.col(label_col).is_not_nan()
    train_df = train_df.filter(label_present)
    val_df = val_df.filter(label_present)
    if train_df.height == 0 or val_df.height == 0:
        raise ValueError(
            f"fold {fold_id} has no labelled rows (train={train_df.height}, val={val_df.height})"
        )
    return train_df, val_df


def fold_seed(seed: int, fold_id: int) -> int:
    """返回拟合单个滚动前向窗口时使用的随机种子。

    折的**索引**在此处是拟合输入，而不是仅供标记的标签。共有六处按此方式派生种子；它们统一调用
    这里的定义，使这种关联只有一个来源，不会出现六份各自漂移的实现：

    * ``tabular_dl.py``：每折、每次运行
    * ``latent_factors/cv.py``：每折、每次运行
    * ``deep_learning.py``：每折、每次运行
    * ``darts_forecasting.py``：每折、每次运行；该值还会进入模型自身的 ``random_state``，而不只是
      进程全局 RNG
    * ``gbm.py`` 和下方的 ``_subsample_index``：仅当 ``0.0 < train_sample_frac < 1.0`` 时使用

    **因此，对折重新编号意味着重新拟合，而不是更改标签**；这适用于 `tabular_dl`、
    `latent_factors`、`deep_learning`、`darts_forecasting` 和任何缩减采样运行。``ml4t-diagnostic``
    0.1.4 正是这样做的：按时间顺序输出窗口，使 fold 0 从最近一折变为最早一折。六种模型家族都不
    会在产物中留下种子信号——折对种子的影响在拟合时被消费后就丢弃——因此，迁移若只重标已存结
    果，就会声称它们处于一个全新运行会采用不同种子的编号体系下；注册表随后会在没有任何提示的
    情况下，为新身份提供旧产物。

    改用窗口边界生成种子，可以让重新编号不再改变计算，也是更正确的设计。但这样会改变每个案例
    研究中所有这些模型家族的拟合值；该方案于 2026-09-06 被否决。因此，此行为只记录并加以防护，
    暂不更改：``tests/test_fold_seed_coupling.py`` 固定该派生规则，``utils/cv_splits.py::_assert_chronological``
    会拒绝未按最早优先编号的折集合。若未声明对这些家族重新拟合就改动其中任一规则，正是这两项
    保护要捕获的问题。见 #1056。
    """
    return int(seed) + int(fold_id)


def _subsample_index(n_rows: int, fold_id: int, train_sample_frac: float, seed: int) -> np.ndarray:
    """返回缩减采样运行保留的训练行。只有一个定义，确保所有调用方采用相同结果。"""
    keep = max(1, int(n_rows * train_sample_frac))
    # 缩减采样运行保留哪些行取决于折编号，因此重新编号窗口会导致重新抽样。见 `fold_seed`。
    rng = np.random.default_rng(fold_seed(seed, fold_id))
    return np.sort(rng.choice(n_rows, size=keep, replace=False))


def training_labels_for_split(
    mds: Any,
    split: dict[str, Any],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """返回一个折实际用于拟合的训练标签，不构建设计矩阵。

    用于从标签推导超参数（目前用于确定 Huber 阈值），避免为了读取标签而构造特征矩阵；仅标准差
    计算就可能需要数 GB 内存。
    """
    from utils.modeling import RANDOM_SEED

    if seed is None:
        seed = RANDOM_SEED
    train_df, _ = split_frames(mds, split)
    labels = np.ascontiguousarray(train_df[mds.label_col].to_numpy())
    if train_sample_frac < 1.0:
        labels = np.ascontiguousarray(
            labels[_subsample_index(labels.shape[0], int(split["fold"]), train_sample_frac, seed)]
        )
    return labels


def prepare_raw_folds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[RawFold]:
    """对 *splits* 中的每折执行切片、时序特征替换、清理和抽样。

    该过程与模型家族无关，并会缓存。若任何已声明的折为空，则抛出异常：静默缺少某折会改变结果
    的含义，绝不能被忽略。

    本函数会收集 :func:`iter_raw_folds` 生成器并返回列表，因此按定义会持有整个折集合。若调用方逐折
    消费并立即释放，应直接使用生成器；这能限制大面板上的峰值内存。
    """
    from utils.modeling import RANDOM_SEED

    key = _fold_key(
        mds, splits, train_sample_frac=train_sample_frac, seed=RANDOM_SEED if seed is None else seed
    )
    if key in _RAW_MEMO:
        return _RAW_MEMO[key]
    folds = list(
        iter_raw_folds(
            mds, splits, train_sample_frac=train_sample_frac, seed=seed, use_cache=use_cache
        )
    )
    return _memoize(_RAW_MEMO, key, folds) if holds_in_memory(mds, splits) else folds


def iter_raw_folds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
):
    """逐折生成准备结果，构建完成后仅持有当前一折。

    准备规则与 :func:`prepare_raw_folds` 相同；后者会将生成结果收集为列表。

    使用生成器的原因：每个家族都会把原始折转换为第二份完整设计矩阵——线性家族会标准化，GBM 会
    转为 float32——并且两个消费者都已在转换后释放每个原始折。这样能限制转换后的持有量，却无法
    限制峰值，因为首个转换开始前就已经构建了整个原始折集合。us_equities_panel 07_gbm 的实测
    （2026-08-18）：数据集 20.10 GB，float64 原始折集合 31.03 GB，峰值 52.56 GB；只剩 15.52 GB
    的 float32 集合时，内存仍为 35.56 GB。逐折向消费者供数，可从峰值中移除整个原始集合。

    磁盘缓存也采用同样方式逐折写入临时目录，并且只有清单写好后才重命名，因此中断运行不会留下
    后续运行可能读取的半成品。若提前放弃生成器，会留下临时目录；下一次写入时会将其删除。
    """
    from utils.modeling import ID_COLS, RANDOM_SEED

    if seed is None:
        seed = RANDOM_SEED
    if not 0.0 < train_sample_frac <= 1.0:
        raise ValueError("train_sample_frac must be in (0, 1]")

    key = _fold_key(mds, splits, train_sample_frac=train_sample_frac, seed=seed)
    if key in _RAW_MEMO:
        yield from _RAW_MEMO[key]
        return

    case_study = getattr(mds, "case_study_id", "")
        # 未指定案例研究时，产物没有可寻址的存储位置，也无法使其失效，因此此类数据集只在内存中准备。
    directory = None
    if use_cache and case_study:
        root = _cache_root(case_study)
        directory = (root / key) if root is not None else None
    stale = False
    if directory is not None and directory.exists():
        cached_ids = _cached_fold_ids(directory)
        if cached_ids is not None and len(cached_ids) == len(splits):
            # 出于逐折构建的相同原因，也逐折读取。
            for fold_id in cached_ids:
                yield _read_fold(directory, fold_id)
            return
        # 若缓存条目由旧布局写入或未完整写完，就在此修复，避免之后每次运行都静默地缓存未命中。
        stale = True

    dataset: pl.DataFrame = mds.dataset
    if not isinstance(dataset, pl.DataFrame):
        raise TypeError("fold preparation requires a polars dataset")

    feature_names = list(mds.feature_names)
    label_col = mds.label_col
    eval_label_col = mds.eval_label_col
    date_col = mds.date_col
    entity_col = mds.entity_cols[0] if mds.entity_cols else None
    date_dtype = dataset.schema[date_col]

    has_temporal = (
        mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names
    )
    id_cols = [column for column in dataset.columns if column in ID_COLS]

        # 案例研究声明了设计矩阵采用的精度。无论如何都固定为 float64，会使声明 float32 的案例研究先
        # 支付宽精度内存成本，再转换回低精度；在 nasdaq100_microstructure 上，每折会因此多占 2.9 GB，
        # 随后又被减半。
    design_dtype = (
        np.float32 if getattr(mds, "feature_dtype", "float64") == "float32" else np.float64
    )

    staging = None
    records: list[dict[str, int]] = []
    if directory is not None and (stale or not directory.exists()):
        try:
            if stale:
                import shutil

                shutil.rmtree(directory)
            staging = _open_staging(directory)
        except OSError:
        # 缓存无法写入，不应成为运行失败的理由。
            staging = None

    for split in splits:
        fold_id = int(split["fold"])
        train_df, val_df = split_frames(mds, split)

            # 仅固定设计矩阵的 dtype。分类标签是整数；强制转换为浮点数会改变模型家族实际拟合的目标。
        #
            # 直接请求 `order="c"`，而不是之后再修正布局。polars 默认采用 Fortran 顺序，因此
            # `_contiguous` 过去会分配第二份完整设计矩阵，并同时持有两份，直到 F 顺序原数组离开作用域。
            # 在 4,000,000 x 88 的 float32 数据帧上实测：若直接请求 polars 输出目标布局，仅需 1.31 GB；
            # 先生成原布局再转换会额外产生 2.63 GB 临时内存，总矩阵为 1.31 GB。两种路径的值逐位相同
            # （已检查含空值的 float32、float64，以及双向转换的混合精度帧），因此这不改变准备结果，
            # `FOLD_PREPARATION_VERSION` 无需更新。
        X_train = _contiguous(train_df.select(feature_names).to_numpy(order="c"), design_dtype)
        X_val = _contiguous(val_df.select(feature_names).to_numpy(order="c"), design_dtype)
        y_train = np.ascontiguousarray(train_df[label_col].to_numpy())
        y_val = np.ascontiguousarray(val_df[label_col].to_numpy())
        y_eval = np.ascontiguousarray(val_df[eval_label_col].to_numpy()) if eval_label_col else None

        # 仅对训练行抽样。验证集从不抽样：样本外 IC 始终基于完整切片计算，因此缩减只改变计算成本，
        # 不改变测量内容。
        if train_sample_frac < 1.0:
            index = _subsample_index(X_train.shape[0], fold_id, train_sample_frac, seed)
            X_train = _contiguous(X_train[index], design_dtype)
            y_train = np.ascontiguousarray(y_train[index])

        global _BUILT
        _BUILT += 1
        raw = RawFold(
            fold=fold_id,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            y_eval=y_eval,
            meta=val_df.select(id_cols),
            dates=val_df[date_col].to_numpy(),
            entities=val_df[entity_col].to_numpy() if entity_col else None,
        )
        if staging is not None:
            try:
                records.append(_write_fold(staging, raw))
            except OSError:
                staging = None
            # 每个引用该折数组的局部变量都会在 yield 前释放，因此即使消费者不保留任何内容，内存中也只
            # 会留下一个折，而不是两个。
        del X_train, y_train, X_val, y_val, y_eval, train_df, val_df
        yield raw
        del raw

    if staging is not None and len(records) == len(splits):
        try:
            _close_staging(staging, directory, directory.name, records)
        except OSError:
            pass


def prepare_standardized_folds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """为需要该格式的模型家族准备折数据，并执行缺失值填补和标准化。

    每个折集合在进程中只准备一次。同一标准化家族的所有配置都会看到相同数组，这既正确又节省开销：
    转换取决于训练行，而非模型；逐配置计算只会引入结果不一致的机会。
    """
    from utils.modeling import RANDOM_SEED

    key = _fold_key(
        mds, splits, train_sample_frac=train_sample_frac, seed=RANDOM_SEED if seed is None else seed
    )
    if key in _STANDARDIZED_MEMO:
        return _STANDARDIZED_MEMO[key]
    may_hold = holds_in_memory(mds, splits)
    # 标准化数组是设计矩阵的第二份完整副本；在大型面板上，单份副本就达到数十 GB。通过生成器获取原始
    # 折后，进入和离开此处的过程中都只同时保留一个折。`prepare_raw_folds` 会先构建整个原始集合，而
    # 原始集合占据了峰值内存中更大的一部分。
    # 先删除备忘缓存条目，否则循环期间原始折列表仍会保留在内存中。
    _RAW_MEMO.pop(key, None)
    standardized = [
        standardized_fold(raw)
        for raw in iter_raw_folds(
            mds, splits, train_sample_frac=train_sample_frac, seed=seed, use_cache=use_cache
        )
    ]
    return _memoize(_STANDARDIZED_MEMO, key, standardized) if may_hold else standardized


def prepare_gbm_folds_from_mds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """基于共享原始准备结果，将折数据转换为 LightGBM 的原生精度。

    耗时较高的部分——切片、时序特征替换、清理和抽样——由 :func:`prepare_raw_folds` 执行，标准化
    家族也使用同一结果，因此案例研究无论拟合多少个家族都只需支付一次成本。GBM 专属的处理是
    :func:`gbm_fold`，即精度转换。

    只有整个折集合可放入备忘缓存预算时才会留在进程中。若面板折集合达到数十 GB，缓存就会拒绝保存，
    每构建下一折时便释放上一折，从而限制按折顺序运行时的内存。
    """
    from utils.modeling import RANDOM_SEED

    key = _fold_key(
        mds, splits, train_sample_frac=train_sample_frac, seed=RANDOM_SEED if seed is None else seed
    )
    if key in _GBM_MEMO:
        return _GBM_MEMO[key]
    may_hold = holds_in_memory(mds, splits)
    task_type = getattr(mds, "task_type", "regression")
    class_values = getattr(mds, "class_values", None)
    # float32 是设计矩阵的第二份副本，因此逐折获取原始数据，并在转换后立即释放。使用生成器限制的是
    # 峰值内存，而不只是之后保留的内存：`prepare_raw_folds` 会在首次转换之前构建所有折，使完整原始
    # 集合与逐步增长的转换结果同时驻留。旧实现于 2026-08-18 在 us_equities_panel 07_gbm 上的实测：
    # 数据集 20.10 GB，float64 原始集合 31.03 GB，峰值 52.56 GB；最终只剩 15.52 GB float32 集合时，
    # 内存仍为 35.56 GB。
    # 先删除备忘缓存条目，否则循环期间原始折列表仍会保留在内存中。
    _RAW_MEMO.pop(key, None)
    cast = [
        gbm_fold(raw, task_type=task_type, class_values=class_values)
        for raw in iter_raw_folds(
            mds, splits, train_sample_frac=train_sample_frac, seed=seed, use_cache=use_cache
        )
    ]
    return _memoize(_GBM_MEMO, key, cast) if may_hold else cast


# ---------------------------------------------------------------------------
# 模型家族适配器——成本较低的部分
# ---------------------------------------------------------------------------


def standardized_fold(raw: RawFold) -> dict[str, Any]:
    """为不能处理缺失值的家族执行中位数填补和标准化。

    由 :data:`PREPROCESSING_ID` 声明预处理规则。填补器和缩放器只在训练行上拟合，再应用于验证集，
    因此不会将验证集统计量带入拟合。
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    # 标准化矩阵沿用原始折的精度。若此处固定为 float64，单精度设计矩阵就会立即升精度；声明 float32
    # 的案例研究既承受了精度损失，又在拟合期间继续占用宽精度数组的内存。
    design_dtype = raw.X_train.dtype if raw.X_train.dtype == np.float32 else np.float64
    X_train = _contiguous(preprocessor.fit_transform(raw.X_train), design_dtype)
    X_val = _contiguous(preprocessor.transform(raw.X_val), design_dtype)
    # SimpleImputer 会删除训练行中完全缺失的特征，因此设计矩阵会静默变窄，而记录的特征列表仍声称保留
    # 了全部列。实际拟合列与声明列不同，比运行直接失败更糟。
    if X_train.shape[1] != raw.X_train.shape[1]:
        raise ValueError(
            f"fold {raw.fold}: imputation dropped "
            f"{raw.X_train.shape[1] - X_train.shape[1]} feature column(s) that are entirely "
            "missing in this fold's training rows; the declared feature list no longer "
            "describes the design matrix"
        )
    # 若训练数据中的某列为常数或完全缺失，缩放结果会成为非有限值。标准化后的均值为零，因此替换为零
    # 可保留该列，同时使其不起作用。
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "fold": raw.fold,
        "X_train": X_train,
        "X_val": X_val,
        "y_train": raw.y_train,
        "y_val": raw.y_val,
        "y_eval": raw.y_eval,
        "meta_pl": raw.meta,
        "meta": None,
        "dates": raw.dates,
        "entities": raw.entities,
        "n_train": raw.n_train,
        "n_val": raw.n_val,
        "preprocessor": preprocessor,
    }


def gbm_fold(
    raw: RawFold,
    *,
    task_type: str = "regression",
    class_values: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """将设计矩阵转换为 LightGBM 原生精度，并保留缺失值。

    不填补缺失值，也不缩放：提升树按特征排序进行切分，标准化不会改变排序；缺失值则由树路由到
    自身分支，若用中位数填补，就会替换成一个虚构观测值。

    只转换设计矩阵，标签仍保持 float64。这与被替代的 pandas 折准备不同：LightGBM 无论如何都会
    将标签转换为自身精度，因此拟合结果完全一致（实测平方误差和 huber 均无差异）。而 ``y_eval``
    是计算 IC 的目标值，标准化家族也会保持其 float64。若在此转换标签，就会让 GBM IC 和线性模型
    IC 对同一指标采用略有差异的数值。
    """
    fold = {
        "fold": raw.fold,
        "X_train": np.ascontiguousarray(raw.X_train, dtype=np.float32),
        "X_val": np.ascontiguousarray(raw.X_val, dtype=np.float32),
        "y_train": raw.y_train,
        "y_val": raw.y_val,
        "y_eval": raw.y_eval,
        "meta_pl": raw.meta,
        "meta": None,
        "dates": raw.dates,
        "entities": raw.entities,
        "n_train": raw.n_train,
        "n_val": raw.n_val,
    }
    if task_type == "classification" and class_values:
        # LightGBM 要求类别连续且从 0 开始；原始类别值仍保存在 y_* 中。
        lookup = {value: index for index, value in enumerate(class_values)}
        fold["y_train_lgb"] = np.array([lookup[value] for value in raw.y_train], dtype=np.int32)
        fold["y_val_lgb"] = np.array([lookup[value] for value in raw.y_val], dtype=np.int32)
    else:
        # 此字段始终存在，调用方可以直接将 fold["y_train_lgb"] 传给 booster，而无需判断任务类型。
        # 回归任务无需重新映射，该字段就是原始标签。
        fold["y_train_lgb"] = raw.y_train
        fold["y_val_lgb"] = raw.y_val
    return fold
