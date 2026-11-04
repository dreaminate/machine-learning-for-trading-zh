"""在不重新拟合的情况下，重新标记注册表中模型拟合时使用的折编号。

``ml4t-diagnostic`` 0.1.4 改为按时间顺序生成滚动前推窗口，因此原先作为最新窗口的折 0
变成了最早的窗口。窗口本身并未移动——该库的测试会固定变更前后的
``(train_start, train_end, val_start, val_end)`` 元组——拟合值也未改变；变化的只有每个窗口
关联的整数编号。因此该版本发布前登记的所有结果仍带有旧编号；又由于整个
``computation`` 都参与哈希，同一配置使用旧编号拟合得到的每个训练身份都与当前解析的身份
不同。

为了重新编号而重新拟合，正是 ``AGENTS.md`` 规则 6 所指出的高成本错误。本模块直接修改
编号。确保安全的原则是先复现：每个要改写的派生值，都先根据存储内容重新计算，并与原存储值
核对。若迁移无法复现旧身份，就不应写入新身份；因此任何核对失败都会拒绝迁移，而不是只发出
警告。

有五处带有折编号并参与身份计算，而非只有一处：

``computation.cv.folds``
    折编号本身。
``computation.cv.identity``
    对各折行计算的 :func:`value_digest`，因此折编号也包含在哈希内容中。
``computation.expected_prediction_keys.digest``
    对符合资格的验证行中的 ``(symbol, timestamp, fold)`` 计算 :func:`value_digest`。重算
    该摘要需要对应的数据框，因此规划阶段会读取预测制品。
``computation.input_data_spec.splits``
    窗口的第二份副本，其中折编号以字符串形式保存；包含它的载荷也有一个 ``fingerprint``。
``computation.model.effective_params_by_fold`` and
``computation.task.imbalance.effective_class_weights_by_fold``
    以折编号为键的字典。

出于相同原因，``case_studies/utils/strategy_analysis.py`` 也独立列出前四项，作为留出期
重拟合允许修改的字段。

身份变更会沿链路传递到训练之后：预测身份源自训练哈希，回测身份源自预测哈希，正式总体的
哈希则根据其成员摘要计算。因此，折重新编号也会改变这些身份；若某个引用未同步更新，就会变成
失效引用，而非只是编号过时。最后的完整性检查因此不会列出需要更新的表——这种清单会漏掉
日后新增的表——而是扫描注册表中的每个文本列，查找是否仍有引用指向已迁移的身份。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import uuid
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import polars as pl

from case_studies.utils.artifact_digest import _PARQUET_WRITE_SETTINGS, value_digest

from .specs import (
    backtest_hash_from_parts,
    canonical_json,
    compute_hash,
    prediction_hash_from_parts,
    training_hash_from_spec,
)

# 各生产方实际使用的折索引路径组件形式：``fold_3``、``fold_08``、``fold_3.parquet``。
# 这里会保留零填充位数，因为同一注册表中的生产方可能采用不同形式——
# ``models/fold_3.joblib`` 与 ``models/<candidate>/fold_08/`` 并存；若重命名时将其
# 规范化，按旧格式 glob 查找的读取方就会失效。
_FOLD_COMPONENT = re.compile(r"^fold_(\d+)((?:\.[^.]+)*)$")

# 在注册表写入的 JSON 文档中，值本身就是折编号的键。此处通过扫描某个注册表训练目录下的
# 每个 JSON 文件确定这些键，而非查询生产方：`fold_extras.json` 使用 `fold_id`，逐折
# sidecar 和深度检查点元数据使用 `fold`。
_FOLD_VALUE_KEYS = frozenset({"fold", "fold_id"})

_SPLIT_FIELDS = ("fold", "train_start", "train_end", "val_start", "val_end")


class FoldRenumberRefusal(Exception):
    """迁移不作猜测的行、文件或表。"""


class IncompleteTrainingRun(FoldRenumberRefusal):
    """已登记但没有任何结果可供迁移沿用的训练运行。

    将此情况与拒绝迁移区分开，因为它并非迁移对注册表理解有误：没有已登记预测集的运行没有
    拟合结果需要保留。若继续保留其旧编号身份，下一次运行该配置时就不会匹配这条记录，而会重新
    拟合——对于未完成的运行，这正是应有行为。此类情况会明确报告，而不会静默跳过。
    """


# ---------------------------------------------------------------------------
# 折编号置换
# ---------------------------------------------------------------------------


def _boundary(value: Any) -> datetime:
    """解析生产方可能采用的各种格式所存储的窗口边界。"""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1]
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:  # pragma: no cover - defensive
        raise FoldRenumberRefusal(f"unparsable window boundary {value!r}") from exc
    return parsed.replace(tzinfo=None)


def _window(fold: Mapping[str, Any]) -> tuple[datetime, datetime, datetime, datetime]:
    missing = [key for key in _SPLIT_FIELDS[1:] if fold.get(key) is None]
    if missing:
        raise FoldRenumberRefusal(f"fold window is missing {missing}")
    return (
        _boundary(fold["train_start"]),
        _boundary(fold["train_end"]),
        _boundary(fold["val_start"]),
        _boundary(fold["val_end"]),
    )


def derive_fold_permutation(folds: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    """将每个已存储折编号映射为 0.1.4 中同一窗口所带的编号。

    根据记录中存储的窗口推导，而非读取配置文件，因此每行迁移记录都有自己的证明，结果也不
    依赖已被改写的配置。新编号取窗口在时间排序中的位置；``generate_cv_splits`` 返回前就会
    按此约定进行断言。

    以下情况会拒绝迁移而不作猜测：窗口重复；存储的编号集合不是 ``0..n-1``（仅选取部分数据折
    的预览结果无法重新编号为连续序列）；或者按验证起始日期排序与按训练起始日期排序结果不一致，
    这说明这些窗口的“时间顺序”存在歧义。
    """
    if len(folds) < 2:
        raise FoldRenumberRefusal("a permutation needs at least two folds")
    by_window: dict[tuple[datetime, ...], int] = {}
    for fold in folds:
        window = _window(fold)
        if window in by_window:
            raise FoldRenumberRefusal(f"two folds share the window {window[0].date()}..")
        by_window[window] = int(fold["fold"])
    stored = sorted(by_window.values())
    if stored != list(range(len(stored))):
        raise FoldRenumberRefusal(f"stored fold ids are not 0..n-1: {stored}")
    by_validation = sorted(by_window, key=lambda w: (w[2], w[3], w[0], w[1]))
    by_training = sorted(by_window, key=lambda w: (w[0], w[1], w[2], w[3]))
    if by_validation != by_training:
        raise FoldRenumberRefusal("window order by validation start disagrees with training start")
    return {by_window[window]: rank for rank, window in enumerate(by_validation)}


#: 不代表滚动前推折的编号，重新编号时应原样保留。`case_studies/utils/conformal.py:720` 写入
#: ``-1`` 表示 "holdout, no fold partition"；若将其置换，就会把“该行不属于任何折”变成
#: “该行属于某一折”。存储数据中的哨兵值会保留——例如 parquet 列或 fold_extras 项；而规格
#: 中的 `cv.folds` 不接受哨兵值，因为该处应将其视为错误，而非约定。
_NON_FOLD_SENTINELS = frozenset({-1})


def _permute(permutation: Mapping[int, int], fold: Any, *, where: str) -> int:
    if isinstance(fold, bool) or not isinstance(fold, int):
        raise FoldRenumberRefusal(f"{where}: fold id {fold!r} is not an integer")
    if fold not in permutation:
        raise FoldRenumberRefusal(f"{where}: fold id {fold} is outside the permutation")
    return permutation[fold]


def _permute_data(permutation: Mapping[int, int], fold: Any, *, where: str) -> int:
    """置换结果旁记录的折编号；已声明的哨兵值保持原样。"""
    if isinstance(fold, int) and not isinstance(fold, bool) and fold in _NON_FOLD_SENTINELS:
        return fold
    return _permute(permutation, fold, where=where)


# ---------------------------------------------------------------------------
# 文档与路径
# ---------------------------------------------------------------------------


def remap_json_document(
    node: Any,
    permutation: Mapping[int, int],
    *,
    identity_renames: Mapping[str, str] | None = None,
    where: str = "$",
) -> Any:
    """改写注册表所写 JSON 文档中的折编号。

    折编号有两种形式，都会改写：其一是键为 ``fold``/``fold_id``、值为整数；其二是以
    ``fold_<n>`` 命名逐折文件的键。其他内容均原样复制，因此以 epoch 或检查点值为键的字典
    不会改变。

    ``identity_renames`` 还会改写任何与待迁移身份相等的字符串。制品会在各自的 sidecar 中
    记录训练哈希——例如深度检查点元数据中的 ``config_name``，或逐折摘要中的 ``config``。
    若目录已重命名，但其中 sidecar 仍记载旧身份，那么文件内容就与其所在路径不一致。

    规格*不会*通过此函数重映射。规格中的逐折字典以裸 ID 作为键（``"0"``、``"1"``）；
    通用规则无法区分这类字典与其他恰好使用较小整数键的字典。
    :func:`remap_training_spec` 会显式处理这些字段。
    """
    renames = identity_renames or {}
    if isinstance(node, dict):
        remapped: dict[str, Any] = {}
        for key, value in node.items():
            new_key = key
            match = _FOLD_COMPONENT.match(str(key))
            if match is not None:
                new_key = _rename_fold_token(match, permutation, where=f"{where}.{key}")
            if key in _FOLD_VALUE_KEYS and isinstance(value, int) and not isinstance(value, bool):
                new_value: Any = _permute_data(permutation, value, where=f"{where}.{key}")
            else:
                new_value = remap_json_document(
                    value,
                    permutation,
                    identity_renames=renames,
                    where=f"{where}.{key}",
                )
            if new_key in remapped:
                raise FoldRenumberRefusal(f"{where}: remapped key {new_key!r} collides")
            remapped[new_key] = new_value
        return remapped
    if isinstance(node, list):
        return [
            remap_json_document(
                item, permutation, identity_renames=renames, where=f"{where}[{index}]"
            )
            for index, item in enumerate(node)
        ]
    if isinstance(node, str):
        return renames.get(node, node)
    return node


def _rename_fold_token(match: re.Match[str], permutation: Mapping[int, int], *, where: str) -> str:
    digits, suffix = match.group(1), match.group(2)
    new_id = _permute(permutation, int(digits), where=where)
    return f"fold_{new_id:0{len(digits)}d}{suffix}"


def remap_relative_path(
    relative: PurePosixPath,
    permutation: Mapping[int, int],
    identity_renames: Mapping[str, str] | None = None,
) -> PurePosixPath:
    """改写制品路径中的每个 ``fold_<n>`` 组件，并保留其前导零。

    不会将前导零统一格式，因为同一注册表中的不同生产方可能使用不同形式——
    ``models/fold_3.joblib`` 和 ``models/<candidate>/fold_08/``。若规范化成一种形式，
    只按另一种形式 glob 查找的读取方就无法再找到对应文件。
    """
    renames = identity_renames or {}
    parts: list[str] = []
    for part in relative.parts:
        match = _FOLD_COMPONENT.match(part)
        if match is None:
            # 一个身份会以两种形式出现在路径中。其一是独立目录名，如
            # `predictions/<prediction_hash>/`，以及训练目录中的候选路径
            # `models/<training_hash>/fold_08/`。其二是在快照文件路径的开头，例如
            # `_snapshots/<date>-<name>/<prediction_hash>.conformal_widths.parquet`。若只匹配完整路径组件，
            # 第二种形式中的已退役身份就会留在文件名中。
            if part in renames:
                parts.append(renames[part])
                continue
            head, dot, rest = part.partition(".")
            parts.append(f"{renames[head]}{dot}{rest}" if head in renames else part)
            continue
        parts.append(_rename_fold_token(match, permutation, where=str(relative)))
    return PurePosixPath(*parts) if parts else relative


# ---------------------------------------------------------------------------
# 训练规格
# ---------------------------------------------------------------------------


def _cv_identity(folds: Sequence[Mapping[str, Any]]) -> str:
    return value_digest(pl.DataFrame([dict(fold) for fold in folds]))


def _input_fingerprint(input_data_spec: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in input_data_spec.items() if key != "fingerprint"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _expected_keys_digest(frame: pl.DataFrame) -> str:
    return value_digest(frame, ("symbol", "timestamp", "fold"))


def _strip_fold_bearing(spec: Mapping[str, Any]) -> dict[str, Any]:
    """移除所有涉及折编号的字段后得到的规格。

    剩余内容在源规格与目标规格之间必须逐字节一致。比较剩余内容，才能让“我只改写了折编号”
    成为可验证、也可失败的断言：其他任何地方若有差异，就代表不同的计算，应拒绝而非迁移。
    """
    reduced = copy.deepcopy(dict(spec))
    computation = reduced.get("computation")
    if not isinstance(computation, dict):
        raise FoldRenumberRefusal("spec has no computation block")
    computation.pop("cv", None)
    computation.pop("expected_prediction_keys", None)
    computation.pop("input_data_spec", None)
    model = computation.get("model")
    if isinstance(model, dict):
        model.pop("effective_params_by_fold", None)
    imbalance = (computation.get("task") or {}).get("imbalance")
    if isinstance(imbalance, dict):
        imbalance.pop("effective_class_weights_by_fold", None)
    return reduced


def _remap_fold_keyed(
    mapping: Mapping[str, Any], permutation: Mapping[int, int], *, where: str
) -> dict[str, Any]:
    remapped: dict[str, Any] = {}
    for key, value in mapping.items():
        try:
            stored = int(key)
        except ValueError as exc:
            raise FoldRenumberRefusal(f"{where}: key {key!r} is not a fold id") from exc
        new_key = str(_permute(permutation, stored, where=where))
        if new_key in remapped:
            raise FoldRenumberRefusal(f"{where}: remapped key {new_key} collides")
        remapped[new_key] = copy.deepcopy(value)
    return dict(sorted(remapped.items(), key=lambda item: int(item[0])))


def remap_training_spec(
    spec: Mapping[str, Any],
    permutation: Mapping[int, int],
    *,
    eligible_keys: pl.DataFrame,
) -> dict[str, Any]:
    """返回将折编号重新映射后的 *spec*。

    ``eligible_keys`` 是该运行使用原有编号的验证预测数据框。此参数为必需项，而非可选项，
    因为 ``expected_prediction_keys.digest`` 是基于 fold 列计算的，无法只通过规格推导出新摘要；
    同时，根据此数据框复现已存储摘要，才能证明该数据框正是原摘要的计算依据。
    """
    computation = spec.get("computation")
    if not isinstance(computation, dict):
        raise FoldRenumberRefusal("spec has no computation block")

    cv = computation.get("cv")
    if not isinstance(cv, dict) or not isinstance(cv.get("folds"), list):
        raise FoldRenumberRefusal("spec has no computation.cv.folds")
    stored_identity = cv.get("identity")
    if stored_identity is not None and _cv_identity(cv["folds"]) != stored_identity:
        raise FoldRenumberRefusal("computation.cv.identity does not reproduce from its folds")

    expected = computation.get("expected_prediction_keys")
    if not isinstance(expected, dict) or "digest" not in expected:
        raise FoldRenumberRefusal("spec has no computation.expected_prediction_keys.digest")
    if _expected_keys_digest(eligible_keys) != expected["digest"]:
        raise FoldRenumberRefusal(
            "expected_prediction_keys.digest does not reproduce from the prediction frame"
        )

    input_data_spec = computation.get("input_data_spec")
    has_splits = isinstance(input_data_spec, dict) and "splits" in input_data_spec
    if has_splits:
        if _input_fingerprint(input_data_spec) != input_data_spec.get("fingerprint"):
            raise FoldRenumberRefusal("input_data_spec.fingerprint does not reproduce")

    target = copy.deepcopy(dict(spec))
    target_computation = target["computation"]

    folds = [
        {**dict(fold), "fold": _permute(permutation, int(fold["fold"]), where="computation.cv")}
        for fold in cv["folds"]
    ]
    folds.sort(key=lambda fold: fold["fold"])
    target_computation["cv"]["folds"] = folds
    if stored_identity is not None:
        target_computation["cv"]["identity"] = _cv_identity(folds)

    remapped_keys = eligible_keys.with_columns(
        pl.col("fold").replace_strict(dict(permutation), return_dtype=pl.Int64)
    )
    target_computation["expected_prediction_keys"]["digest"] = _expected_keys_digest(remapped_keys)

    if has_splits:
        splits = []
        for split in input_data_spec["splits"]:
            stored_fold = int(split["fold"])
            new_fold = _permute(permutation, stored_fold, where="input_data_spec.splits")
            # 生产方将此处副本中的折编号以字符串形式写入；必须保留存储类型，因为 fingerprint 是对载荷
            # 进行规范化序列化后计算的。
            splits.append(
                {
                    **dict(split),
                    "fold": str(new_fold) if isinstance(split["fold"], str) else new_fold,
                }
            )
        splits.sort(key=lambda split: int(split["fold"]))
        target_input = target_computation["input_data_spec"]
        target_input["splits"] = splits
        target_input.pop("fingerprint", None)
        target_input["fingerprint"] = _input_fingerprint(target_input)

    model = computation.get("model")
    if isinstance(model, dict) and isinstance(model.get("effective_params_by_fold"), dict):
        target_computation["model"]["effective_params_by_fold"] = _remap_fold_keyed(
            model["effective_params_by_fold"],
            permutation,
            where="computation.model.effective_params_by_fold",
        )
    imbalance = (computation.get("task") or {}).get("imbalance")
    if isinstance(imbalance, dict) and isinstance(
        imbalance.get("effective_class_weights_by_fold"), dict
    ):
        target_computation["task"]["imbalance"]["effective_class_weights_by_fold"] = (
            _remap_fold_keyed(
                imbalance["effective_class_weights_by_fold"],
                permutation,
                where="computation.task.imbalance.effective_class_weights_by_fold",
            )
        )

    if canonical_json(_strip_fold_bearing(spec)) != canonical_json(_strip_fold_bearing(target)):
        raise FoldRenumberRefusal("the relabeled spec differs outside its fold-bearing fields")
    if training_hash_from_spec(target) == training_hash_from_spec(dict(spec)):
        raise FoldRenumberRefusal("the relabeled spec has the identity it started with")
    return target


def remaining_fold_references(document: Any, permutation: Mapping[int, int]) -> list[str]:
    """返回 *document* 中仍包含待重映射折编号的路径。

    将其用于迁移后的规格，作为字段清单无法提供的完整性检查：若日后规格增加了含有折编号的
    字段，此处会发现它，而不会让它悄然保留旧编号。
    """
    moved = {stored for stored, new in permutation.items() if stored != new}
    found: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in _FOLD_VALUE_KEYS and isinstance(value, int) and value in moved:
                    found.append(f"{path}.{key}")
                if _FOLD_COMPONENT.match(str(key)) is not None:
                    found.append(f"{path}.{key}")
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{path}[{index}]")

    walk(document, "$")
    return found


# ---------------------------------------------------------------------------
# 训练运行下游的身份
# ---------------------------------------------------------------------------


def remap_backtest_spec(spec: Mapping[str, Any], prediction_map: Mapping[str, str]) -> dict:
    """改写已存储策略规格元数据中记录的预测身份。

    ``backtest_config.metadata.prediction_hash`` 位于参与哈希的策略规格中，因此预测身份改变后，
    需同步更新两个位置，且二者都会影响新的回测哈希。
    """
    target = copy.deepcopy(dict(spec))
    metadata = (target.get("backtest_config") or {}).get("metadata")
    if isinstance(metadata, dict) and "prediction_hash" in metadata:
        stored = str(metadata["prediction_hash"])
        if stored in prediction_map:
            metadata["prediction_hash"] = prediction_map[stored]
    return target


def remap_population_snapshot(
    snapshot: Mapping[str, Any], member_map: Mapping[str, str]
) -> tuple[dict[str, Any], str]:
    """返回成员已重新编号的快照及其新哈希。"""
    target = copy.deepcopy(dict(snapshot))
    members = target.get("members")
    if not isinstance(members, list):
        raise FoldRenumberRefusal("population snapshot has no member list")
    target["members"] = [member_map.get(str(member), str(member)) for member in members]
    # `supersedes` 指明此代际要替代的上一代，而且该字段位于参与哈希的快照中。若
    # `official_populations.supersedes_hash` 已更新而快照中的 supersedes 保持旧值，同一总体
    # 就会对自身沿革给出两种说法；其存储哈希也会基于过时的值计算。
    superseded = target.get("supersedes")
    if isinstance(superseded, str):
        target["supersedes"] = member_map.get(superseded, superseded)
    return target, compute_hash(canonical_json(target))


def cohort_member_digest(hashes: Iterable[str]) -> str:
    """对一组成员哈希计算 ``cohort_metrics.member_digest`` 摘要。

    此处复制该逻辑，而不导入 ``case_studies.utils.uncertainty``：该模块会导入整套不确定性
    分析依赖，而针对注册表运行的维护流程不应依赖这些内容。``tests/test_fold_renumbering.py``
    会比较两处实现，确保复制的逻辑不会偏离。
    """
    unique = sorted({str(item) for item in hashes})
    return hashlib.sha256("\n".join(unique).encode()).hexdigest()


# ---------------------------------------------------------------------------
# 计划结构
# ---------------------------------------------------------------------------


@dataclass
class TrainingRemap:
    """一次训练运行的重新编号，以及由此推导出的所有内容。"""

    source_hash: str
    target_hash: str
    permutation: dict[int, int]
    target_spec: dict[str, Any]
    prediction_map: dict[str, str] = field(default_factory=dict)
    backtest_map: dict[str, str] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "source_hash": self.source_hash,
            "target_hash": self.target_hash,
            "permutation": {str(key): value for key, value in sorted(self.permutation.items())},
            "prediction_map": dict(sorted(self.prediction_map.items())),
            "backtest_map": dict(sorted(self.backtest_map.items())),
        }


@dataclass
class RenumberPlan:
    """说明迁移将执行的操作，以及会拒绝的情况。"""

    case_study: str
    case_dir: Path
    remaps: list[TrainingRemap] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    population_map: dict[str, str] = field(default_factory=dict)
    cohort_digests: dict[str, str] = field(default_factory=dict)
    unresolved_cohorts: list[str] = field(default_factory=list)
    coverage_renderings: dict[str, int] = field(default_factory=dict)

    @property
    def training_map(self) -> dict[str, str]:
        return {remap.source_hash: remap.target_hash for remap in self.remaps}

    @property
    def prediction_map(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for remap in self.remaps:
            merged.update(remap.prediction_map)
        return merged

    @property
    def backtest_map(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for remap in self.remaps:
            merged.update(remap.backtest_map)
        return merged

    def as_json(self) -> dict[str, Any]:
        return {
            "case_study": self.case_study,
            "case_dir": str(self.case_dir),
            "remaps": [remap.as_json() for remap in self.remaps],
            "unchanged_training": sorted(self.unchanged),
            "incomplete_training": sorted(self.incomplete),
            "refusals": list(self.refusals),
            "population_map": dict(sorted(self.population_map.items())),
            "cohort_digests": dict(sorted(self.cohort_digests.items())),
            "unresolved_cohorts": list(self.unresolved_cohorts),
        }


# ---------------------------------------------------------------------------
# 迁移规划
# ---------------------------------------------------------------------------

# 列出折编号允许出现在存储训练规格中的位置。下方扫描会报告折编号*实际*出现的所有位置；若
# 出现路径不在此集合中，就说明规格新增了一个带折编号、但本模块不会改写的字段。此时会拒绝
# 运行，而不把只改写了一部分的身份迁移过去。单靠字段清单无法进行这项检查：清单说明要改写
# 什么，扫描则核实清单是否仍然完整。
_KNOWN_SPEC_FOLD_PATHS = frozenset(
    {
        "$.computation.cv.folds[].fold",
        "$.computation.input_data_spec.splits[].fold",
        "$.computation.model.effective_params_by_fold",
        "$.computation.task.imbalance.effective_class_weights_by_fold",
    }
)


def spec_fold_reference_paths(spec: Mapping[str, Any], fold_ids: Sequence[int]) -> set[str]:
    """返回 *spec* 中所有包含折编号的路径，并将列表索引折叠处理。

    有三种形式；按名称搜索会漏掉第三种：键名为 ``fold`` 或 ``fold_id``，键名为
    ``fold_<n>``，以及键集合与该运行折编号完全一致的字典。
    ``computation.task.imbalance.effective_class_weights_by_fold`` 就是按第三种规则找到的。
    """
    keyed = {str(fold) for fold in fold_ids}
    found: set[str] = set()

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if keyed and set(node) == keyed:
                found.add(path)
                return
            for key, value in node.items():
                if key in _FOLD_VALUE_KEYS or _FOLD_COMPONENT.match(str(key)) is not None:
                    found.add(f"{path}.{key}")
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for item in node:
                walk(item, f"{path}[]")

    walk(dict(spec), "$")
    return found


def _eligible_keys(run_log: Path, db: sqlite3.Connection, training_hash: str) -> pl.DataFrame:
    """``expected_prediction_keys`` 所覆盖的 ``(symbol, timestamp, fold)`` 数据框。"""
    rows = db.execute(
        "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ? AND split = ? "
        "ORDER BY prediction_hash",
        (training_hash, "validation"),
    ).fetchall()
    for (prediction_hash,) in rows:
        path = run_log / "predictions" / str(prediction_hash) / "predictions.parquet"
        if not path.is_file():
            continue
        frame = pl.read_parquet(path)
        if {"symbol", "timestamp", "fold"} <= set(frame.columns):
            return frame.select("symbol", "timestamp", "fold")
    if not rows:
        raise IncompleteTrainingRun("no prediction set is registered against it")
    raise FoldRenumberRefusal(f"{training_hash}: no validation prediction frame on disk")


def plan_fold_renumbering(case_dir: Path) -> RenumberPlan:
    """推导完整的重新编号方案，不写入任何内容。

    此处会先重新计算迁移将要改写的每个派生值，并与存储值核对。因此，对于无法解释的注册表，
    函数会拒绝并说明原因，而不生成迁移方案。
    """
    run_log = (case_dir / "run_log").resolve()
    plan = RenumberPlan(case_study=case_dir.name, case_dir=case_dir)
    db = sqlite3.connect(f"file:{run_log / 'registry.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        for row in db.execute(
            "SELECT training_hash, spec_json FROM training_runs ORDER BY training_hash"
        ):
            training_hash = str(row["training_hash"])
            try:
                plan_one = _plan_training_run(run_log, db, training_hash, row["spec_json"])
            except IncompleteTrainingRun as incomplete:
                plan.incomplete.append(f"{training_hash}: {incomplete}")
                continue
            except FoldRenumberRefusal as refusal:
                plan.refusals.append(f"{training_hash}: {refusal}")
                continue
            if plan_one is None:
                plan.unchanged.append(training_hash)
            else:
                plan.remaps.append(plan_one)
        _plan_downstream(db, plan)
    finally:
        db.close()
    return plan


def _plan_training_run(
    run_log: Path, db: sqlite3.Connection, training_hash: str, spec_json: str
) -> TrainingRemap | None:
    spec = json.loads(spec_json)
    if training_hash_from_spec(copy.deepcopy(spec)) != training_hash:
        raise FoldRenumberRefusal("stored training_hash does not reproduce from its spec")
    folds = ((spec.get("computation") or {}).get("cv") or {}).get("folds")
    if not isinstance(folds, list) or not folds:
        raise FoldRenumberRefusal("no computation.cv.folds to renumber")
    fold_ids = [int(fold["fold"]) for fold in folds]
    if len(folds) == 1:
        # 留出期重拟合使用一个推导出的窗口，其编号不属于滚动前推折编号范围。该编号不会改变，对其
        # 强行生成置换也不合适。
        return None
    permutation = derive_fold_permutation(folds)
    if all(stored == new for stored, new in permutation.items()):
        return None
    unknown = spec_fold_reference_paths(spec, fold_ids) - _KNOWN_SPEC_FOLD_PATHS
    if unknown:
        raise FoldRenumberRefusal(f"fold ids in unhandled spec fields: {sorted(unknown)}")

    eligible = _eligible_keys(run_log, db, training_hash)
    target_spec = remap_training_spec(spec, permutation, eligible_keys=eligible)
    target_hash = training_hash_from_spec(copy.deepcopy(target_spec))
    remap = TrainingRemap(training_hash, target_hash, permutation, target_spec)

    for prediction in db.execute(
        "SELECT prediction_hash, checkpoint_kind, checkpoint_value, split "
        "FROM prediction_sets WHERE training_hash = ? ORDER BY prediction_hash",
        (training_hash,),
    ):
        stored = str(prediction["prediction_hash"])
        version = target_spec.get("identity_version")
        parts = (prediction["checkpoint_value"], prediction["split"])
        kwargs = {
            "checkpoint_kind": prediction["checkpoint_kind"],
            "identity_version": version,
        }
        if prediction_hash_from_parts(training_hash, *parts, **kwargs) != stored:
            raise FoldRenumberRefusal(f"prediction {stored} does not reproduce from its parts")
        remap.prediction_map[stored] = prediction_hash_from_parts(target_hash, *parts, **kwargs)

    for backtest in db.execute(
        "SELECT backtest_hash, prediction_hash, spec_json FROM backtest_runs "
        f"WHERE prediction_hash IN ({','.join('?' * len(remap.prediction_map))}) "
        "ORDER BY backtest_hash",
        tuple(remap.prediction_map),
    ):
        stored = str(backtest["backtest_hash"])
        strategy = json.loads(backtest["spec_json"])
        # `backtest_hash_from_parts` 会从策略规格本身读取版本。已存储规格中的 `version: 2` 是策略
        # schema 版本，并非身份版本；若在此将其传入，就会按旧记录从未使用过的带版本路径计算回测哈希。
        version = strategy.get("identity_version")
        if (
            backtest_hash_from_parts(
                str(backtest["prediction_hash"]), strategy, identity_version=version
            )
            != stored
        ):
            raise FoldRenumberRefusal(f"backtest {stored} does not reproduce from its parts")
        target_strategy = remap_backtest_spec(strategy, remap.prediction_map)
        remap.backtest_map[stored] = backtest_hash_from_parts(
            remap.prediction_map[str(backtest["prediction_hash"])],
            target_strategy,
            identity_version=version,
        )
    return remap


def _plan_downstream(db: sqlite3.Connection, plan: RenumberPlan) -> None:
    """总体及 cohort 摘要；它们基于待迁移的身份集合计算。"""
    prediction_map = plan.prediction_map
    backtest_map = plan.backtest_map

    populations = db.execute(
        "SELECT population_hash, member_kind, snapshot_json FROM official_populations "
        "ORDER BY created_at"
    ).fetchall()
    for population in populations:
        stored = str(population["population_hash"])
        snapshot = json.loads(population["snapshot_json"])
        if compute_hash(canonical_json(snapshot)) != stored:
            plan.refusals.append(f"population {stored}: snapshot does not reproduce its hash")
            continue
        members = prediction_map if population["member_kind"] == "prediction" else backtest_map
        # 快照会指明其退役的代际，因此若总体的祖先发生变化，必须在该祖先之后重新映射总体。
        # 记录按创建顺序读取，也就是代际链的先后顺序。
        chained = dict(members)
        chained.update(plan.population_map)
        _, target = remap_population_snapshot(snapshot, chained)
        if target != stored:
            plan.population_map[stored] = target

    for cohort in db.execute(
        "SELECT cohort_type, stage, label, family, leader_hash, member_digest FROM cohort_metrics "
        "WHERE member_digest IS NOT NULL"
    ):
        key = (
            f"{cohort['cohort_type']}/{cohort['stage']}/{cohort['label']}/{cohort['family']}"
            f" (leader {cohort['leader_hash']})"
        )
        members = _reproduce_cohort_members(db, cohort)
        if members is None:
            plan.unresolved_cohorts.append(key)
            continue
        plan.cohort_digests[str(cohort["member_digest"])] = cohort_member_digest(
            backtest_map.get(member, member) for member in members
        )


# 描述 cohort 的限定范围；按顺序尝试，仅当本次计算的摘要与行旁存储的摘要一致时才接受。
# 这里不会因结果看起来合理就予以信任：若限定后无法复现存储摘要，该记录就不属于此 cohort，
# 并会交由第 20 阶段的单元格重新计算 `unresolved_cohorts`。`cohort_type` 表示固定的维度：
# `family` 固定模型族和标签，`stagelabel` 固定某阶段的标签，`label` 只固定标签。
# `BacktestExplorer.best` 随后会应用覆盖率和无交易回测规则，但注册表未记录这两项；因此，
# 若存储的 cohort 数量远小于其限定范围，就无法仅凭注册表重建。


def _reproduce_cohort_members(db: sqlite3.Connection, cohort: sqlite3.Row) -> list[str] | None:
    scoped = db.execute(
        "SELECT b.backtest_hash AS backtest_hash, b.stage AS stage, t.family AS family "
        "FROM backtest_runs b "
        "JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash "
        "JOIN training_runs t ON t.training_hash = p.training_hash "
        "WHERE t.label = ?",
        (cohort["label"],),
    ).fetchall()
    if cohort["family"] is not None:
        scoped = [row for row in scoped if row["family"] == cohort["family"]]
    if not scoped:
        return None
    candidates: list[list[str]] = [[row["backtest_hash"] for row in scoped]]
    if cohort["stage"] is not None:
        candidates.append(
            [row["backtest_hash"] for row in scoped if row["stage"] == cohort["stage"]]
        )
    for candidate in candidates:
        if candidate and cohort_member_digest(candidate) == cohort["member_digest"]:
            return candidate
    return None


# ---------------------------------------------------------------------------
# 应用迁移
# ---------------------------------------------------------------------------

#: 列出因折编号重映射而变化的身份及其映射关系。迁移会更新此清单中的列，但清单本身无法证明
#: 更新完整；这由 :func:`surviving_identity_references` 检查。该函数读取 schema，而非此元组，
#: 因此日后新加的表会使迁移失败，而不会被静默漏掉。
_IDENTITY_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("training", "training_runs", "training_hash"),
    ("training", "prediction_sets", "training_hash"),
    ("training", "candidate_fold_completions", "training_hash"),
    ("training", "candidate_fold_completions", "candidate_identity"),
    ("training", "execution_attempts", "scientific_identity"),
    ("prediction", "prediction_sets", "prediction_hash"),
    ("prediction", "prediction_coverage", "prediction_hash"),
    ("prediction", "prediction_metrics", "prediction_hash"),
    ("prediction", "fold_metrics", "prediction_hash"),
    ("prediction", "backtest_runs", "prediction_hash"),
    ("prediction", "official_population_members", "member_hash"),
    ("backtest", "backtest_runs", "backtest_hash"),
    ("backtest", "backtest_metrics", "backtest_hash"),
    ("backtest", "backtest_fold_metrics", "backtest_hash"),
    ("backtest", "backtest_paired_metrics", "challenger_hash"),
    ("backtest", "backtest_paired_metrics", "benchmark_hash"),
    ("backtest", "cohort_metrics", "leader_hash"),
    ("backtest", "official_population_members", "member_hash"),
    ("population", "official_populations", "population_hash"),
    ("population", "official_populations", "supersedes_hash"),
    ("population", "official_population_members", "population_hash"),
)

#: 保存折编号的列，以及用于确定每行适用哪种置换的身份。
_FOLD_ID_COLUMNS: tuple[tuple[str, str], ...] = (
    ("candidate_fold_completions", "training_hash"),
    ("fold_metrics", "prediction_hash"),
    ("backtest_fold_metrics", "backtest_hash"),
)

#: 在写入最终折编号前，加到原编号上的临时偏移量。置换是一一对应关系，因此逐行写回时可能与
#: 尚未移动的记录冲突——例如将 0 -> 9，而编号 9 仍然存在——这些表的主键会拒绝该操作。
#: 此偏移量不可能是任何折编号，因此中间状态有明确区分，不只是“不太可能”发生冲突。
_FOLD_ID_OFFSET = 1_000_000

#: 恒等置换，不移动任何编号；用于所属运行不需要重新编号的目录树。
_IDENTITY_PERMUTATION: dict[int, int] = {fold: fold for fold in range(1024)}


def _table_columns(db: sqlite3.Connection, table: str) -> list[str]:
    return [str(row[1]) for row in db.execute(f"PRAGMA table_info({table})")]


def _tables(db: sqlite3.Connection) -> list[str]:
    return [
        str(row[0])
        for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    ]


#: 用于有意记录已退役身份的列。`training_identity_migrations` 用来记录迁移后结果原有的身份，
#: 因此其来源信息列引用已退役身份正是该表的用途。`target_training_hash` 则有意不豁免：若
#: *target* 本身是已退役身份，说明先前迁移的结果再次迁移时没有携带原迁移记录。这是真正的
#: 缺陷，应当使迁移失败。
_RETIRED_IDENTITY_IS_EXPECTED: frozenset[tuple[str, str]] = frozenset(
    {
        ("training_identity_migrations", "source_training_hash"),
        ("training_identity_migrations", "prediction_map_json"),
        ("training_identity_migrations", "proof_json"),
    }
)


def surviving_identity_references(
    db: sqlite3.Connection, retired: Iterable[str]
) -> list[tuple[str, str, str]]:
    """返回所有仍使用已退役迁移身份的 ``(table, column, value)``。

    此处读取 schema，而非依赖手写的列清单，因此本模块编写后加入的表也会被检查。此项检查可
    使不完整的迁移失败：仍以已退役身份为键的记录属于失效引用，而非编号过时；只查询已经迁移
    的表无法发现这类问题。
    """
    retired_set = {str(value) for value in retired}
    if not retired_set:
        return []
    found: list[tuple[str, str, str]] = []
    for table in _tables(db):
        for column in _table_columns(db, table):
            if (table, column) in _RETIRED_IDENTITY_IS_EXPECTED:
                continue
            for (value,) in db.execute(
                f'SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL'
            ):
                if not isinstance(value, str):
                    continue
                if value in retired_set:
                    found.append((table, column, value))
                    continue
                hits = {token for token in re.findall(r"[0-9a-f]{12}", value)} & retired_set
                for hit in sorted(hits):
                    found.append((table, column, hit))
    return found


def _remap_parquet(source: Path, target: Path, permutation: Mapping[int, int]) -> bool:
    """将 *source* 写入 *target*，并重新标记其折编号列；若无此列则返回 False。"""
    columns = set(pl.read_parquet_schema(source))
    fold_column = next((name for name in ("fold", "fold_id") if name in columns), None)
    if fold_column is None:
        return False
    frame = pl.read_parquet(source)
    dtype = frame.schema[fold_column]
    stored = frame.get_column(fold_column).drop_nulls().cast(pl.Int64).unique().to_list()
    unknown = sorted(set(stored) - set(permutation) - _NON_FOLD_SENTINELS)
    if unknown:
        raise FoldRenumberRefusal(f"{source}: fold ids {unknown} are outside the permutation")
    mapping = {**{sentinel: sentinel for sentinel in _NON_FOLD_SENTINELS}, **dict(permutation)}
    frame = frame.with_columns(
        # `default=None` 会将空折编号作为空值保留，而不会因此失败。置换未覆盖的值已在上方
        # 拒绝，因此不会有其他值到达此默认分支并被悄悄置空。
        pl.col(fold_column).cast(pl.Int64).replace_strict(mapping, default=None).cast(dtype)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(target, **_PARQUET_WRITE_SETTINGS)
    return True


def _copy_artifact_tree(
    source_dir: Path,
    target_dir: Path,
    permutation: Mapping[int, int],
    *,
    spec_override: Mapping[str, Any] | None = None,
    identity_renames: Mapping[str, str] | None = None,
) -> None:
    """按新的折编号将 *source_dir* 下的文件树物化到 *target_dir*。

    若文件内容无需改变，则创建硬链接，而非复制；新路径下的拟合制品仍是原来那个文件——共用
    同一个 inode，而非另建一个碰巧内容相同的副本。只改写包含折编号的文档。
    """
    renames = identity_renames or {}
    moves_nothing = (
        spec_override is None
        and not renames
        and all(stored == new for stored, new in permutation.items())
    )
    for source in sorted(source_dir.rglob("*")):
        if moves_nothing and source.is_file():
            target = target_dir / source.relative_to(source_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
            continue
        if source.is_dir():
            continue
        relative = PurePosixPath(source.relative_to(source_dir).as_posix())
        target = target_dir / remap_relative_path(relative, permutation, renames)
        target.parent.mkdir(parents=True, exist_ok=True)
        if spec_override is not None and relative.as_posix() == "spec.json":
            target.write_text(json.dumps(spec_override, indent=2, sort_keys=True) + "\n")
            continue
        _write_migrated_file(source, target, permutation, renames)


def _under(run_log: Path, stored: str) -> Path:
    """解析注册表中记录的路径；该路径相对于案例研究根目录。

    记录值的形式为 ``run_log/training/...``。迁移期间，解析所依据的目录树是暂存目录，而非
    其旁边正在使用的 ``run_log``。
    """
    relative = PurePosixPath(stored)
    if relative.parts and relative.parts[0] == "run_log":
        return run_log.joinpath(*relative.parts[1:])
    return run_log.parent / relative


def _identity_owners(plan: RenumberPlan) -> dict[str, tuple[str, dict[int, int]]]:
    """返回每个待迁移身份、其新身份及用于迁移它的置换。"""
    owners: dict[str, tuple[str, dict[int, int]]] = {}
    for remap in plan.remaps:
        owners[remap.source_hash] = (remap.target_hash, remap.permutation)
        for stored, new in remap.prediction_map.items():
            owners[stored] = (new, remap.permutation)
        for stored, new in remap.backtest_map.items():
            owners[stored] = (new, remap.permutation)
    return owners


def _permutation_for_path(
    relative: PurePosixPath, owners: Mapping[str, tuple[str, dict[int, int]]]
) -> dict[int, int]:
    """返回路径中身份对应的置换；若无身份，则返回恒等置换。

    三种身份目录树之外的文件会通过路径中的运行哈希来标明其所属运行，因此应从路径中读取要
    应用到文件内容上的置换，而非从上层传入。
    """
    for part in relative.parts:
        owner = owners.get(part) or owners.get(part.partition(".")[0])
        if owner is not None:
            return owner[1]
    return _IDENTITY_PERMUTATION


def _write_migrated_file(
    source: Path,
    target: Path,
    permutation: Mapping[int, int],
    renames: Mapping[str, str],
) -> None:
    """将单个文件写入新路径；仅当文件名中包含折编号或运行身份时才改写内容。"""
    if source.suffix == ".parquet" and _remap_parquet(source, target, permutation):
        return
    if source.suffix == ".json":
        try:
            document = json.loads(source.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            document = None
        if document is not None:
            remapped = remap_json_document(document, permutation, identity_renames=renames)
            if remapped != document:
                target.write_text(json.dumps(remapped, indent=1) + "\n")
                return
    os.link(source, target)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rename_identities(db: sqlite3.Connection, kind: str, mapping: Mapping[str, str]) -> None:
    """改写某一类身份的所有存储位置，并避免出现临时地址冲突。

    通过保留前缀分两轮写入。身份置换可能将某个存储值映射到另一个尚未改写的值；若只做单轮更新，
    就会触发主键冲突，甚至可能更糟地将同一行改写两次。
    """
    if not mapping:
        return
    db.execute("DROP TABLE IF EXISTS temp._identity_map")
    db.execute("CREATE TEMP TABLE _identity_map (old TEXT PRIMARY KEY, new TEXT NOT NULL)")
    db.executemany(
        "INSERT INTO temp._identity_map (old, new) VALUES (?, ?)", sorted(mapping.items())
    )
    for column_kind, table, column in _IDENTITY_COLUMNS:
        if column_kind != kind or table not in _tables(db):
            continue
        db.execute(
            f'UPDATE "{table}" SET "{column}" = '
            f"(SELECT 'migrating:' || m.new FROM temp._identity_map m WHERE m.old = \"{column}\") "
            f'WHERE "{column}" IN (SELECT old FROM temp._identity_map)'
        )
        db.execute(
            f'UPDATE "{table}" SET "{column}" = substr("{column}", 11) '
            f"WHERE \"{column}\" LIKE 'migrating:%'"
        )
    db.execute("DROP TABLE temp._identity_map")


def _renumber_fold_ids(db: sqlite3.Connection, plan: RenumberPlan) -> None:
    """按生成对应制品的运行所用置换，重新标记所有已存储的 ``fold_id``。"""
    permutation_by_training = {remap.source_hash: remap.permutation for remap in plan.remaps}
    prediction_owner = {
        prediction: remap.source_hash
        for remap in plan.remaps
        for prediction in remap.prediction_map
    }
    backtest_owner = {
        backtest: remap.source_hash for remap in plan.remaps for backtest in remap.backtest_map
    }
    owners = {
        "candidate_fold_completions": permutation_by_training.keys().__contains__,
        "fold_metrics": prediction_owner.__contains__,
        "backtest_fold_metrics": backtest_owner.__contains__,
    }
    resolve = {
        "candidate_fold_completions": lambda key: key,
        "fold_metrics": prediction_owner.get,
        "backtest_fold_metrics": backtest_owner.get,
    }
    for table, key_column in _FOLD_ID_COLUMNS:
        if table not in _tables(db):
            continue
        updates: list[tuple[int, int]] = []
        for rowid, key, fold_id in db.execute(
            f'SELECT rowid, "{key_column}", fold_id FROM "{table}"'
        ):
            if not owners[table](str(key)):
                continue
            permutation = permutation_by_training[resolve[table](str(key))]
            moved = _permute_data(permutation, int(fold_id), where=table)
            # 若折编号映射到自身——它可能是已声明的哨兵值，也可能是置换的固定点——就保持不变，
            # 不添加偏移量。偏移量会无条件加上，只对大于或等于偏移量的值减去；因此若将偏移量
            # 作用于负哨兵值，该值会变成偏移后的结果，而无法还原为原值。
            if moved != int(fold_id):
                updates.append((moved, int(rowid)))
        if not updates:
            continue
        db.executemany(
            f'UPDATE "{table}" SET fold_id = ? + {_FOLD_ID_OFFSET} WHERE rowid = ?', updates
        )
        db.execute(
            f'UPDATE "{table}" SET fold_id = fold_id - {_FOLD_ID_OFFSET} '
            f"WHERE fold_id >= {_FOLD_ID_OFFSET}"
        )


def _rewrite_documents(db: sqlite3.Connection, plan: RenumberPlan, run_log: Path) -> None:
    """改写已存储的 JSON，以及名称中包含折编号或身份的制品路径。"""
    training_map = plan.training_map
    prediction_map = plan.prediction_map
    permutation_by_target = {remap.target_hash: remap.permutation for remap in plan.remaps}

    db.executemany(
        "UPDATE training_runs SET spec_json = ? WHERE training_hash = ?",
        [(canonical_json(remap.target_spec), remap.target_hash) for remap in plan.remaps],
    )

    backtest_updates = []
    for backtest_hash, spec_json in db.execute(
        "SELECT backtest_hash, spec_json FROM backtest_runs"
    ):
        remapped = remap_backtest_spec(json.loads(spec_json), prediction_map)
        rewritten = json.dumps(remapped, sort_keys=True, separators=(",", ":"))
        if rewritten != spec_json:
            backtest_updates.append((rewritten, str(backtest_hash)))
    db.executemany(
        "UPDATE backtest_runs SET spec_json = ? WHERE backtest_hash = ?", backtest_updates
    )

    population_updates = []
    for population_hash, member_kind, snapshot_json in db.execute(
        "SELECT population_hash, member_kind, snapshot_json FROM official_populations"
    ):
        members = prediction_map if member_kind == "prediction" else plan.backtest_map
        chained = dict(members)
        chained.update(plan.population_map)
        snapshot, _ = remap_population_snapshot(json.loads(snapshot_json), chained)
        population_updates.append((canonical_json(snapshot), str(population_hash)))
    db.executemany(
        "UPDATE official_populations SET snapshot_json = ? WHERE population_hash = ?",
        population_updates,
    )

    completion_updates = []
    source_by_target = {remap.target_hash: remap.source_hash for remap in plan.remaps}
    for rowid, training_hash, fitted, shard, settings_json in db.execute(
        "SELECT rowid, training_hash, fitted_state_path, prediction_shard_path, "
        "resolved_settings_json FROM candidate_fold_completions"
    ):
        target_hash = str(training_hash)
        permutation = permutation_by_target.get(target_hash)
        if permutation is None:
            continue
        source_hash = source_by_target[target_hash]
        renames = {source_hash: target_hash}
        fitted_path = str(remap_relative_path(PurePosixPath(str(fitted)), permutation, renames))
        shard_path = str(remap_relative_path(PurePosixPath(str(shard)), permutation, renames))
        settings = remap_json_document(
            json.loads(settings_json), permutation, identity_renames=renames
        )
        if isinstance(settings, dict) and "training_hash" in settings:
            settings["training_hash"] = training_map.get(
                str(settings["training_hash"]), target_hash
            )
        completion_updates.append(
            (
                fitted_path,
                _sha256_file(_under(run_log, fitted_path)),
                shard_path,
                _sha256_file(_under(run_log, shard_path)),
                canonical_json(settings),
                int(rowid),
            )
        )
    db.executemany(
        "UPDATE candidate_fold_completions SET fitted_state_path = ?, fitted_state_digest = ?, "
        "prediction_shard_path = ?, prediction_shard_digest = ?, resolved_settings_json = ? "
        "WHERE rowid = ?",
        completion_updates,
    )

    db.executemany(
        "UPDATE cohort_metrics SET member_digest = ? WHERE member_digest = ?",
        [(new, old) for old, new in plan.cohort_digests.items()],
    )


def _record_migrations(db: sqlite3.Connection, plan: RenumberPlan) -> None:
    """将审计记录与数据行一并保存在注册表已有的对应表中。"""
    if "training_identity_migrations" not in _tables(db):
        return
    from .store import _utc_now

    db.executemany(
        "INSERT OR REPLACE INTO training_identity_migrations (target_training_hash, "
        "source_training_hash, target_spec_json, prediction_map_json, proof_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                remap.target_hash,
                remap.source_hash,
                canonical_json(remap.target_spec),
                canonical_json(remap.prediction_map),
                canonical_json(
                    {
                        "migrated_fields": ["computation.cv.folds"],
                        "migration": "fold-renumbering",
                        "permutation": {
                            str(key): value for key, value in sorted(remap.permutation.items())
                        },
                        "backtest_map": dict(sorted(remap.backtest_map.items())),
                    }
                ),
                _utc_now(),
            )
            for remap in plan.remaps
        ],
    )


def _foreign_key_violations(db: sqlite3.Connection) -> dict[str, int]:
    """按 ``"child -> parent"`` 汇总失效引用，与 ``PRAGMA foreign_key_check`` 的检查口径一致。"""
    counted: dict[str, int] = {}
    for row in db.execute("PRAGMA foreign_key_check"):
        key = f"{row[0]} -> {row[2]}"
        counted[key] = counted.get(key, 0) + 1
    return counted


def _table_counts(db: sqlite3.Connection) -> dict[str, int]:
    return {
        table: int(db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        for table in _tables(db)
    }


def _build_staging_tree(run_log: Path, staging: Path, plan: RenumberPlan) -> None:
    staging.mkdir(parents=True)
    moved = {"training", "predictions", "backtest"}
    owner = _identity_owners(plan)
    renames = {stored: new for stored, (new, _) in owner.items()}
    for entry in sorted(run_log.iterdir()):
        if entry.name in moved:
            continue
        # 实时数据库旁的备份是当前注册表的快照，应留在被替换的旧目录树中，而不随数据迁入新目录树；
        # 否则它们会被误认为是新编号体系下可恢复的状态。
        if entry.name.startswith("registry.db"):
            continue
        if entry.is_file():
            os.link(entry, staging / entry.name)
            continue
        # `run_log` 下的其他内容也会按身份目录树的方式迁移，而不是整体硬链接。`_snapshots` 中
        # 每个预测集各有一个 conformal 区间宽度文件，以预测哈希命名，并包含 `fold_id` 列；若
        # 原样复制，文件名中会保留已退役的身份，数据中也会保留旧折编号。
        for source in sorted(entry.rglob("*")):
            if not source.is_file():
                continue
            relative = PurePosixPath(source.relative_to(run_log).as_posix())
            permutation = _permutation_for_path(relative, owner)
            target = staging / remap_relative_path(relative, permutation, renames)
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_migrated_file(source, target, permutation, renames)
    # 通过 SQLite 创建注册表的一致性副本，而非直接从文件系统复制：实时数据库旁有预写日志，
    # 只复制数据库文件可能会漏掉最新提交。
    with (
        closing(sqlite3.connect(run_log / "registry.db")) as source_db,
        closing(sqlite3.connect(staging / "registry.db")) as target_db,
    ):
        source_db.backup(target_db)

    training_map = plan.training_map
    prediction_map = plan.prediction_map
    backtest_map = plan.backtest_map
    permutation_by_source = {remap.source_hash: remap.permutation for remap in plan.remaps}
    spec_by_source = {remap.source_hash: remap.target_spec for remap in plan.remaps}

    for kind, mapping in (
        ("training", training_map),
        ("predictions", prediction_map),
        ("backtest", backtest_map),
    ):
        source_root = run_log / kind
        if not source_root.is_dir():
            continue
        (staging / kind).mkdir(parents=True, exist_ok=True)
        for source_dir in sorted(source_root.iterdir()):
            if not source_dir.is_dir():
                continue
            stored = source_dir.name
            target_dir = staging / kind / mapping.get(stored, stored)
            renames: dict[str, str] = {}
            if kind == "training":
                permutation = permutation_by_source.get(stored, _IDENTITY_PERMUTATION)
                override = spec_by_source.get(stored)
                if stored in training_map:
                    renames = {stored: training_map[stored]}
            elif kind == "predictions":
                owner = next(
                    (remap.source_hash for remap in plan.remaps if stored in remap.prediction_map),
                    None,
                )
                permutation = permutation_by_source.get(owner or "", _IDENTITY_PERMUTATION)
                override = None
            else:
                # 回测的 `spec.json` 包含 `backtest_config.metadata.prediction_hash`，该值既属于参与哈希
                # 的策略规格，也会与注册表记录比较。若目录树未经修改就复制，文件与注册表对回测所用的
                # 预测集就会记载不一致。
                permutation = _IDENTITY_PERMUTATION
                override = None
                renames = dict(prediction_map)
            _copy_artifact_tree(
                source_dir,
                target_dir,
                permutation,
                spec_override=override,
                identity_renames=renames,
            )


def _prediction_key_frame(frame: pl.DataFrame, *, legacy: bool) -> pl.DataFrame:
    """按计算原摘要时的格式，返回预测数据框的键列。

    `completeness._canonical_key_column` 会先将时间键规范化为 UTC 微秒，再生成其格式；否则，同一
    时刻的 `Date` 和 `Datetime("ms")` 会呈现为不同字符串，因而无法连接。规范化之前登记的记录，其
    摘要是对直接转换成字符串的值计算的。若迁移时用当前格式重新计算摘要，就会在重新编号的同时
    悄悄改变键格式，此时“摘要发生变化”就同时代表两种变化。此处会尝试两种格式，并选择能复现
    存储摘要的格式来计算新摘要。
    """
    from .completeness import _prediction_key_columns

    if "fold" in frame.columns and "fold_id" not in frame.columns:
        frame = frame.rename({"fold": "fold_id"})
    columns = _prediction_key_columns(frame)
    rendered = []
    for name in columns:
        dtype = frame.schema[name]
        if name == "fold_id":
            rendered.append(pl.col(name).cast(pl.Int64))
        elif not legacy and (dtype == pl.Date or isinstance(dtype, pl.Datetime)):
            rendered.append(pl.col(name).cast(pl.Datetime("us")).cast(pl.String).alias(name))
        else:
            rendered.append(pl.col(name).cast(pl.String))
    return frame.select(*rendered)


def _rewrite_prediction_coverage(
    db: sqlite3.Connection, plan: RenumberPlan, staging: Path, original: Path
) -> dict[str, int]:
    """重新计算描述已改写预测数据框的覆盖证据。

    `prediction_coverage` 保存预测制品摘要和键列摘要，而键列中包含折编号。重新标记数据框后，
    三个摘要都要改变；`PredictionResult.completeness` 会将制品与记录的摘要比较。因此，只迁移
    身份而不更新覆盖证据，会导致所有已迁移预测都被报告为不完整，锁定回测读取到的也会是此结果。

    每一行改写前，都要根据当初生成该行的原数据框复现其摘要：制品摘要必须精确一致，键摘要则要
    在两种格式中至少有一种能够复现。若该行并非 `complete`，或两种格式都无法复现，就会拒绝
    迁移，而不会直接重新计算。
    """
    db.row_factory = sqlite3.Row
    updates: list[tuple[str, str, str | None, str]] = []
    renderings: dict[str, int] = {"current": 0, "legacy": 0}
    for stored, migrated in sorted(plan.prediction_map.items()):
        row = db.execute(
            "SELECT * FROM prediction_coverage WHERE prediction_hash = ?", (migrated,)
        ).fetchone()
        if row is None:
            continue
        if row["status"] != "complete":
            raise FoldRenumberRefusal(
                f"prediction {stored} has {row['status']!r} coverage; its expected keys "
                "cannot be reconstructed from the artifact"
            )
        if row["expected_key_digest"] != row["actual_key_digest"]:
            raise FoldRenumberRefusal(
                f"prediction {stored} records different expected and actual key digests "
                "under a complete coverage row"
            )
        before = pl.read_parquet(original / "predictions" / stored / "predictions.parquet")
        after = pl.read_parquet(staging / "predictions" / migrated / "predictions.parquet")
        recorded = row["artifact_digest"]
        if recorded is not None and value_digest(before) != recorded:
            raise FoldRenumberRefusal(
                f"prediction {stored} does not match its recorded artifact digest"
            )
        rendered = None
        for legacy in (False, True):
            keys = _prediction_key_frame(before, legacy=legacy)
            if value_digest(keys, tuple(keys.columns)) == row["expected_key_digest"]:
                rendered = legacy
                break
        if rendered is None:
            raise FoldRenumberRefusal(f"prediction {stored} coverage digests do not reproduce")
        renderings["legacy" if rendered else "current"] += 1
        keys = _prediction_key_frame(after, legacy=rendered)
        digest = value_digest(keys, tuple(keys.columns))
        updates.append(
            (digest, digest, value_digest(after) if recorded is not None else None, migrated)
        )
    db.executemany(
        "UPDATE prediction_coverage SET expected_key_digest = ?, actual_key_digest = ?, "
        "artifact_digest = ? WHERE prediction_hash = ?",
        updates,
    )
    return renderings


def _rewrite_staged_registry(staging: Path, original: Path, plan: RenumberPlan) -> None:
    with closing(sqlite3.connect(staging / "registry.db")) as db:
        db.execute("PRAGMA foreign_keys = OFF")
        db.execute("BEGIN IMMEDIATE")
        try:
            _renumber_fold_ids(db, plan)
            _rename_identities(db, "training", plan.training_map)
            _rename_identities(db, "prediction", plan.prediction_map)
            _rename_identities(db, "backtest", plan.backtest_map)
            _rename_identities(db, "population", plan.population_map)
            _rewrite_documents(db, plan, staging)
            plan.coverage_renderings = _rewrite_prediction_coverage(db, plan, staging, original)
            _record_migrations(db, plan)
            db.commit()
        except Exception:
            db.rollback()
            raise


def verify_fold_renumbering(staging: Path, retired: Path, plan: RenumberPlan) -> dict[str, Any]:
    """将迁移后的目录树与待替换目录树逐项核对；有任何不一致即拒绝。

    通过复现来核验，而非让结果自证正确：根据新规格重新计算新身份，确认已退役身份均已移除，并
    检查拟合制品仍是原文件、拥有相同的 inode，而不只是确认文件存在。进行最后一项检查，是因为
    训练运行会直接使用磁盘上的制品，而不会校验制品身份（issue #987）；若拟合状态被错误折的副本
    静默替换，下游流程不会发现。
    """
    report: dict[str, Any] = {}
    # 当前注册表中已经存在孤儿记录——`us_firm_characteristics` 有六条，是删除过期留出记录
    # 后留下的——因此要求数量为零会因为既存问题而拒绝正确的迁移。迁移必须避免新增孤儿；
    # 通过比较每个 (table, parent) 的计数即可确认这一点。
    with closing(sqlite3.connect(retired / "registry.db")) as before_db:
        baseline = _foreign_key_violations(before_db)
    with closing(sqlite3.connect(staging / "registry.db")) as db:
        db.row_factory = sqlite3.Row
        after = _foreign_key_violations(db)
        introduced = {
            key: (baseline.get(key, 0), count)
            for key, count in after.items()
            if count > baseline.get(key, 0)
        }
        if introduced:
            raise FoldRenumberRefusal(f"migration introduced dangling references: {introduced}")
        report["foreign_key_violations"] = dict(sorted(after.items()))
        report["foreign_key_violations_before"] = dict(sorted(baseline.items()))
        moved = (plan.training_map, plan.prediction_map, plan.backtest_map, plan.population_map)
        retired_identities = {stored for mapping in moved for stored in mapping} - {
            new for mapping in moved for new in mapping.values()
        }
        surviving = surviving_identity_references(db, retired_identities)
        if surviving:
            raise FoldRenumberRefusal(f"retired identities still referenced: {surviving[:5]}")
        for remap in plan.remaps:
            row = db.execute(
                "SELECT spec_json FROM training_runs WHERE training_hash = ?",
                (remap.target_hash,),
            ).fetchone()
            if row is None:
                raise FoldRenumberRefusal(f"migrated training {remap.target_hash} is absent")
            if training_hash_from_spec(json.loads(row["spec_json"])) != remap.target_hash:
                raise FoldRenumberRefusal(
                    f"migrated training {remap.target_hash} does not reproduce its own hash"
                )
        for unchanged in plan.unchanged:
            if (
                db.execute(
                    "SELECT 1 FROM training_runs WHERE training_hash = ?", (unchanged,)
                ).fetchone()
                is None
            ):
                raise FoldRenumberRefusal(f"unmigrated training {unchanged} disappeared")
        report["table_counts"] = _table_counts(db)

    with closing(sqlite3.connect(retired / "registry.db")) as before_db:
        report["table_counts_before"] = _table_counts(before_db)

    # 各表行数保持不变：重新编号只迁移身份，不会新增或删除结果。只有审计表会增长，因为每个
    # 已迁移运行都会新增一行。
    differing = {
        table: (report["table_counts_before"].get(table), count)
        for table, count in report["table_counts"].items()
        if table != "training_identity_migrations"
        and report["table_counts_before"].get(table) != count
    }
    if differing:
        raise FoldRenumberRefusal(f"row counts moved during migration: {differing}")

    same_file = 0
    for remap in plan.remaps:
        source_dir = retired / "training" / remap.source_hash
        target_dir = staging / "training" / remap.target_hash
        if not target_dir.is_dir():
            raise FoldRenumberRefusal(f"migrated training tree {remap.target_hash} is absent")
        for source in sorted(source_dir.rglob("*")):
            if not source.is_file() or source.suffix in {".json", ".parquet"}:
                continue
            relative = PurePosixPath(source.relative_to(source_dir).as_posix())
            target = target_dir / remap_relative_path(
                relative, remap.permutation, {remap.source_hash: remap.target_hash}
            )
            if not target.is_file():
                raise FoldRenumberRefusal(f"fitted artifact {relative} is absent after migration")
            if target.stat().st_ino != source.stat().st_ino:
                raise FoldRenumberRefusal(
                    f"fitted artifact {relative} is a copy, not the file it was"
                )
            same_file += 1
    report["fitted_artifacts_unmoved"] = same_file

    # 数据库扫描看不到文件名。`_snapshots` 的文件名使用其所属预测集的哈希，因此即使所有表中
    # 的引用都已更新，整棵目录树照搬仍会在路径中残留已退役的身份；此检查会发现这一点。
    stale_paths = [
        str(path.relative_to(staging))
        for path in staging.rglob("*")
        if _path_names_a_retired_identity(path.relative_to(staging), retired_identities)
    ]
    if stale_paths:
        raise FoldRenumberRefusal(f"retired identities still in artifact paths: {stale_paths[:5]}")
    report["artifact_paths_checked"] = True
    return report


def _path_names_a_retired_identity(relative: Path, retired: Iterable[str]) -> bool:
    retired_set = set(retired)
    for part in relative.parts:
        if part in retired_set or part.partition(".")[0] in retired_set:
            return True
    return False


def apply_fold_renumbering(case_dir: Path, plan: RenumberPlan) -> dict[str, Any]:
    """原位重新标记注册表；若迁移失败，则使其保持原样。

    新目录树会在旧目录旁构建，并在触及任一目录树前完成验证，因此在交换开始前任意步骤失败，
    注册表都保持不变。交换通过同一目录中的两次重命名完成；被替换的目录树会保留而不删除，
    因此此函数返回时，磁盘上仍有恢复注册表所需的一切内容。
    """
    if plan.refusals:
        raise FoldRenumberRefusal(f"plan holds {len(plan.refusals)} refusals; nothing applied")
    if not plan.remaps:
        raise FoldRenumberRefusal("plan renumbers nothing")
    # 工作树中的案例研究目录通过 `run_log` 符号链接访问规范制品库中的注册表。若只更换符号
    # 链接，迁移后的目录树会留在工作树中，而规范制品库保持不变。因此应在数据实际所在位置
    # 完成切换，并让符号链接继续指向该位置。
    run_log = (case_dir / "run_log").resolve()
    store_dir = run_log.parent
    retired = store_dir / "run_log.pre-fold-renumber"
    if retired.exists():
        raise FoldRenumberRefusal(f"{retired} exists; an earlier migration was not cleaned up")
    staging = store_dir / f".run_log.migrating.{uuid.uuid4().hex}"
    try:
        _build_staging_tree(run_log, staging, plan)
        _rewrite_staged_registry(staging, run_log, plan)
        report = verify_fold_renumbering(staging, run_log, plan)
        os.replace(run_log, retired)
        try:
            os.replace(staging, run_log)
        except Exception:
            os.replace(retired, run_log)
            raise
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    report["retired_tree"] = str(retired)
    return report
