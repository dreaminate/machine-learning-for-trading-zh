"""用于登记训练运行、预测集与回测运行的函数。"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .specs import (
    SUPPORTED_IDENTITY_VERSIONS,
    _hashable_strategy_spec,
    _validate_spec,
    backtest_hash_from_parts,
    build_training_spec,
    canonical_json,
    prediction_hash_from_parts,
    project_training_identity,
    training_hash_from_spec,
)
from .store import (
    _backtest_dir,
    _case_dir,
    _git_hash,
    _infer_stage,
    _open_registry,
    _prediction_dir,
    _save_json,
    _save_parquet,
    _timestamps_as_utc,
    _training_dir,
    _upsert_wide_metrics,
    _utc_now,
    causal_identities_retired,
    current_causal_identities,
)

logger = logging.getLogger(__name__)

VALID_PREDICTION_SPLITS = frozenset({"validation", "holdout"})

# schema 迁移新增的列，因此不可变记录可能并未包含这些列，且这并非记录自身发生了变化。不会因 NULL 而回填其他列；为什么可空列不等同于迁移新增列，见回填逻辑处的注释。
MIGRATION_BACKFILLED_COLUMNS = frozenset(
    {
        "refutation_n_successful",
        "refutation_placebo_json",
        "refutation_placebo_t_json",
        "refutation_frozen_fraction",
        "covariance_type",
    }
)
MAX_PREDICTION_STD_RATIO = 100.0


def _atomic_save_json(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        _save_json(temporary, data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sampling_reduced(spec_json: str | None) -> bool:
    """父训练运行是否声明了抽样缩减。

    每个模型族都会记录 ``computation.sampling``，并将各自的无操作值写入其中：未缩减时，计数形式为 0，比例形式为 1.0（``deep_learning.py``、``gbm.py``、``linear.py``、``tabular_dl.py`` 和 ``latent_factors/adapter.py`` 都会构造该字典；在重建锁定请求前，也都会按这一确切结构进行比较）。
    其他值都表示预览抽取的样本少于该运行声明的数量。
    """
    if not spec_json:
        return False
    try:
        computation = json.loads(spec_json).get("computation")
    except (TypeError, ValueError):
        return False
    sampling = (computation or {}).get("sampling") if isinstance(computation, dict) else None
    if not isinstance(sampling, dict):
        return False
    for key, value in sampling.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value != (1.0 if key.endswith("_frac") else 0):
            return True
    return False


def _artifacts_mapping(artifacts: object) -> dict[str, str]:
    """将 ``{name: {"sha256": ...}}`` 转为扁平映射，并丢弃未固定任何内容的记录。

    这里与 :func:`_files_mapping` 一样会去掉 ``sha256:`` 前缀，因为带前缀的摘要与不带前缀的摘要永远无法匹配，校验逻辑就会悄然放过这类运行。九个当前注册表中的 3,359 条记录都不带此前缀，因此目前不会改变任何结果；但 ``darts_forecasting.py`` 已会构造 ``{"dataset": ..., "sha256": f"sha256:{...}"}`` 这样的记录，而 ``tests/fixture_registry.py`` 在将这种结构交给本函数之前就已经会去掉此前缀。
    """
    if not isinstance(artifacts, dict):
        return {}
    return {
        str(name): str(record["sha256"]).removeprefix("sha256:")
        for name, record in sorted(artifacts.items())
        if isinstance(record, dict) and record.get("sha256")
    }


#: latent adapter 的 ``files`` 中用不同名称指代同一制品的 role。
#: 保护逻辑按名称逐项比较，因此无论读取器扩展到何种程度，``evaluation_label`` 和
#: ``eval_label`` 都不会彼此比较——同一个文件被固定了两次，却一次也没有经过比较。
#: 在添加此逻辑之前检查九个当前注册表，发现唯一案例是
#: ``us_firm_characteristics/fwd_class_1m``：四个 latent 运行将 04c53aa6a847 固定为
#: ``evaluation_label``，而 gbm、linear 和 tabular_dl 运行将同一 sha 固定为
#: ``eval_label``。同一 label 内所有 eval-label sha 都一致，因此合并这两种名称
#: 不会拒绝当前可以登记的任何记录。
_FILES_ROLE_ALIASES = {"evaluation_label": "eval_label"}


def _files_mapping(files: object) -> dict[str, str]:
    """将由 ``{role, sha256}`` 项组成的 ``files`` 列表转为同样的映射，并以 role 为键。

    去掉 ``sha256:`` 前缀，使 latent 运行的固定值可以与其他模型族记录的不带前缀的摘要比较；同时，将 ``_FILES_ROLE_ALIASES`` 中的 role 改成其他模型族使用的名称。两条记录使用同一 role 表示规格有缺陷，而非合法的第二个数据版本，因此不允许后出现的记录悄然覆盖前一条。
    """
    if not isinstance(files, list):
        return {}
    mapping: dict[str, str] = {}
    for record in files:
        if not isinstance(record, dict):
            continue
        role, sha = record.get("role"), record.get("sha256")
        if not role or not sha:
            continue
        digest = str(sha).removeprefix("sha256:")
        name = _FILES_ROLE_ALIASES.get(str(role), str(role))
        if mapping.setdefault(name, digest) != digest:
            raise ValueError(
                f"input_data_spec.files pins two shas for role {role!r}: "
                f"{mapping[name]} and {digest}"
            )
    return dict(sorted(mapping.items()))


def _input_artifact_shas(spec: dict | str | None) -> dict[str, str]:
    """训练规格为每个输入制品固定的整文件 sha256。

    生产方会写入以下三种结构；如果读取时只支持一种，那么 1,156 个已登记运行中的 119 个就完全不会受到数据版本校验：

    - ``computation.input_data_spec.artifacts``：``gbm``、``linear`` 和 ``tabular_dl`` 根据 ``mds.input_lineage`` 构造的结构。
    - ``computation.input_data_spec.input_data_spec.artifacts``：``deep_learning`` 将载荷构造成 ``{"input_data_spec": mds.input_lineage, ...}``（见 ``case_studies/utils/deep_learning.py``），因此同一映射会多嵌套一层。这是嵌套层级不同，不是契约不同。
    - ``computation.input_data_spec.files``：由 ``{role, sha256}`` 组成且带有 ``sha256:`` 前缀的列表，这是 latent adapter 记录的结构。

    只有读取这三种结构，``_enforce_input_artifact_vintage`` 才能覆盖其声称要覆盖的运行总体。在扩展读取范围之前，对九个当前注册表的测量结果显示：新增读取的 119 个运行不会引入该规则应拒绝的冲突——它们固定的每一对 (label, artifact) 都彼此一致。因此，这一改动会扩大今后的校验范围，但不会追溯性地拒绝任何已登记运行。
    """
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except (TypeError, ValueError):
            return {}
    if not isinstance(spec, dict):
        return {}
    computation = spec.get("computation")
    if not isinstance(computation, dict):
        return {}
    input_data_spec = computation.get("input_data_spec")
    if not isinstance(input_data_spec, dict):
        return {}
    if mapping := _artifacts_mapping(input_data_spec.get("artifacts")):
        return mapping
    nested = input_data_spec.get("input_data_spec")
    if isinstance(nested, dict) and (mapping := _artifacts_mapping(nested.get("artifacts"))):
        return mapping
    return _files_mapping(input_data_spec.get("files"))


def _registered_artifact_shas(db, *, label: str) -> dict[str, set[str]]:
    """按制品名称列出已登记且使用 *label* 拟合的运行所依据的 sha。

    范围限定到 label，是因为名为 ``label`` 的制品对应 ``labels/<label>.parquet``：不同 label 本来就是不同文件，因此仅按名称比较会拒绝所有合法运行。缩小范围不会影响案例研究级制品（``financial``、``model_based``），因为一个案例研究的各个 label 都使用相同文件进行拟合；若有案例不符合这一点，按 label 分别比较才是正确做法。
    """
    shas: dict[str, set[str]] = {}
    for (spec_json,) in db.execute("SELECT spec_json FROM training_runs WHERE label = ?", (label,)):
        for name, sha in _input_artifact_shas(spec_json).items():
            shas.setdefault(name, set()).add(sha)
    return shas


def _declared_artifact_supersessions(db, *, artifact_name: str, sha256: str) -> set[str]:
    """沿替代链回溯，返回 *artifact_name* 的每个 sha256 已声明替代的版本。

    这里返回的是整条祖先链，而非单条边。第二次有意重新生成会形成链条：C 替代 B，而 B 已替代 A。总体中仍可能存在基于 A 拟合的运行，因为声明会使某个版本不再供未来运行使用，却不会删除已使用该版本的运行。若只读取一条边，就会要求 C 也声明替代 A；但 :func:`declare_artifact_supersession` 会拒绝这种声明，因为 A 已将 B 记为其后继，而一个 sha 只能有一个后继。因此，这条替代链将无法登记，报错也会指出无法作出的声明。
    """
    predecessors: dict[str, set[str]] = {}
    for successor, superseded in db.execute(
        "SELECT sha256, supersedes_sha256 FROM artifact_supersessions WHERE artifact_name = ?",
        (artifact_name,),
    ):
        predecessors.setdefault(str(successor), set()).add(str(superseded))
    retired: set[str] = set()
    frontier = [sha256]
    while frontier:
        for predecessor in predecessors.get(frontier.pop(), ()):
            if predecessor not in retired:
                retired.add(predecessor)
                frontier.append(predecessor)
    return retired


def _enforce_input_artifact_vintage(db, spec: dict) -> None:
    """运行不得加入一个使用同一制品的不同版本进行拟合的总体。

    训练运行通过整文件 sha256 固定其输入，但随后会直接使用磁盘上的文件进行拟合，而此前没有任何逻辑比较两者。重新生成 stage-03 或 stage-04 制品后，下一个运行就可能基于一个此前该总体中没有任何成员使用过的版本登记；这一变化不会发出提示，混用版本的问题只能等到之后手动比较注册表与磁盘文件时才可能发现。

    这种情况确实可能发生，而且已经发生过。2026-09-07，`fx_pairs` 中有 138 个训练运行固定了一个 `model_based` sha，但磁盘上没有文件带有该 sha；当天稍后重新推导数据又恢复了那些字节。这两次变化都没有任何提示；若在此期间登记一个拟合运行，它就会以一个总体中其他成员都未使用过的版本加入该总体。

    在此处拒绝可以低成本地阻止问题：所有路径都会在拟合前调用 `register_training_run`，因此运行会在仍可撤销变更时停止，而不是等总体已经混入不同版本后才停止。

    有意替代制品是合法操作，因此对此拒绝提供的是明确声明式覆盖，而非绕过机制：:func:`declare_artifact_supersession` 会记录新 sha 替代了哪个 sha，这与发生变化的总体会注明被替代的快照、第二个因果身份会注明将退役的身份相同。每个不同的 sha 都必须声明，因此注册表已经包含两个版本时，单条声明无法只覆盖其中一部分。
    """
    label = spec.get("label")
    incoming = _input_artifact_shas(spec)
    if not incoming or not label:
        return
    for conflict in input_artifact_vintage_conflicts(db, label=str(label), incoming=incoming):
        raise ValueError(conflict.message)


@dataclass(frozen=True)
class ArtifactVintageConflict:
    """磁盘版本不被总体中的运行持有、且未被任何声明退役的一个制品。"""

    artifact_name: str
    label: str
    sha256: str
    undeclared: tuple[str, ...]
    message: str


def input_artifact_vintage_conflicts(
    db, *, label: str, incoming: dict[str, str]
) -> list[ArtifactVintageConflict]:
    """以返回值形式列出 :func:`_enforce_input_artifact_vintage` 将会引发的拒绝。

     将检查与引发异常分开，以便在排入运行链之前就能查询同一问题。由于所有路径都会在拟合前调用 ``register_training_run``，拒绝发生时损失的是一次启动而非一次拟合；但运行链仍会在启动十秒后停止。在 ``scripts/check_input_artifact_vintage.py`` 出现之前，唯一的警示就是这次中止。

     预检必须调用本函数，而不是自行实现一套比较逻辑。重复实现可能与本规则不一致；如果登记时会拒绝、预检却通过，那么这种预检比没有预检更糟，因为它会为一条无法运行的链发出绿灯。
    """
    conflicts: list[ArtifactVintageConflict] = []
    registered = _registered_artifact_shas(db, label=label)
    for name, sha in incoming.items():
        known = registered.get(name)
        if not known or sha in known:
            # 没有可供比较的记录，或者本次运行使用的版本就是总体现有记录所依据的版本。
            continue
        undeclared = sorted(
            known - _declared_artifact_supersessions(db, artifact_name=name, sha256=sha)
        )
        if not undeclared:
            continue
        conflicts.append(
            ArtifactVintageConflict(
                artifact_name=name,
                label=label,
                sha256=sha,
                undeclared=tuple(undeclared),
                message=(
                    f"input artifact {name!r} on disk hashes {sha}, but every training run "
                    f"registered for label {label!r} was fitted on "
                    f"{undeclared if len(undeclared) > 1 else undeclared[0]}. "
                    f"Registering this run would put two vintages of one artifact in the same "
                    f"population with nothing recording it. If the artifact was regenerated on "
                    f"purpose, declare it: declare_artifact_supersession(case_study, {name!r}, "
                    f"sha256={sha!r}, supersedes_sha256={undeclared[0]!r}). If it was not, the "
                    f"artifact on disk is not the one this population was built from - restore "
                    f"it rather than fitting on it."
                ),
            )
        )
    return conflicts


def declare_artifact_supersession(
    case_study: str,
    artifact_name: str,
    *,
    sha256: str,
    supersedes_sha256: str,
    case_dir: Path | None = None,
) -> None:
    """记录 *sha256* 有意替代 *artifact_name* 的 *supersedes_sha256*。

    这是 :func:`_enforce_input_artifact_vintage` 的覆盖声明。作者有意重新生成 stage-03 或 stage-04 制品时，调用一次本函数并指出将退役的 sha，之后读取新文件的所有运行都可以正常登记。

    校验方式与 ``declare_causal_supersedes`` 相同，原因也一样：作者会手动调用此函数，并从报错信息中复制哈希，因此前置版本写错时必须拒绝，而不能将其记录下来。若声明指定的 sha 从未被任何已登记运行用于拟合，它就不能解除任何阻止，却会留在注册表中，使人误以为它确实发挥了作用。

    ``scripts/record_artifact_supersession.py`` 会在新制品的 *sidecar* 中记录相邻的信息——替换后哪些折保持不变——并在成功时调用本函数，因此作者一次操作即可留下两类记录。二者不能互相替代：sidecar 用于判断基于旧文件拟合的锁能否在新文件上重建，并会拒绝不能逐折扩展的替换；本函数则用于判断新训练运行能否加入一个基于旧版本拟合的总体，而在 sidecar 路径拒绝时，这个问题恰好仍然存在。此声明应存入注册表，因为读取它的保护逻辑在登记时运行，此时规格包含 sha，却不包含制品路径。
    """
    if sha256 == supersedes_sha256:
        raise ValueError(f"artifact {artifact_name!r} cannot supersede itself ({sha256})")
    if case_dir is None:
        case_dir = _case_dir(case_study)
    db = _open_registry(case_dir)
    try:
        pinned = {
            sha
            for (spec_json,) in db.execute("SELECT spec_json FROM training_runs")
            for name, sha in _input_artifact_shas(spec_json).items()
            if name == artifact_name
        }
        if supersedes_sha256 not in pinned:
            raise ValueError(
                f"no training run in {case_study}'s registry was fitted on "
                f"{artifact_name!r} at {supersedes_sha256}, so there is nothing to "
                f"supersede. Registered: {sorted(pinned) or 'none'}."
            )
        existing = db.execute(
            "SELECT sha256 FROM artifact_supersessions "
            "WHERE artifact_name = ? AND supersedes_sha256 = ?",
            (artifact_name, supersedes_sha256),
        ).fetchone()
        if existing is not None:
            if existing[0] != sha256:
                raise ValueError(
                    f"artifact {artifact_name!r} already declares {existing[0]} supersedes "
                    f"{supersedes_sha256}; {sha256} cannot also supersede it"
                )
            return
        db.execute(
            "INSERT INTO artifact_supersessions "
            "(artifact_name, sha256, supersedes_sha256, declared_at) VALUES (?, ?, ?, ?)",
            (artifact_name, sha256, supersedes_sha256, _utc_now()),
        )
        db.commit()
    finally:
        db.close()


def _resolved_prediction_label(
    case_study: str, training_hash: str, label: str | None, case_dir: Path
) -> str | None:
    """返回预测集所依据的 label，即其父运行的 label，并与调用方提供的值核对。

    `training_runs.label` 是权威值，且始终存在，因此调用方未传入 label 并非错误，反而是常见情况；每个模型族都会通过 `publish_predictions` 调用此逻辑，而该函数的 `label` 参数是可选的。没有任何模型族运行器会传入此参数。

    如果调用方传入的 label 与父运行不一致，则拒绝该值，而不予采信。若以参数为准，就会给制品标上一个其父训练运行并未据以拟合的 label；之后读取该列的覆盖率保护逻辑就会接受错误的声明、拒绝正确的声明——正是要通过此列从上游捕获的错误。
    """
    registered = None
    try:
        db = _open_registry(case_dir)
        try:
            row = db.execute(
                "SELECT label FROM training_runs WHERE training_hash = ?", (training_hash,)
            ).fetchone()
        finally:
            db.close()
    except sqlite3.Error:
        registered = None
    else:
        registered = row[0] if row and row[0] else None
    if label and registered and label != registered:
        raise ValueError(
            f"predictions of training run {training_hash} are being published as {label!r}, "
            f"but that run is registered against label {registered!r} in {case_study}. One of "
            f"the two is wrong, and stamping the artifact with either would record a "
            f"declaration the other contradicts."
        )
    return label or registered


def _prediction_frame_label(predictions) -> str | None:
    """返回 *predictions* 声明的唯一 label；若未声明则返回 ``None``。"""
    from case_studies.utils.artifact_digest import PREDICTION_LABEL_COLUMN

    if predictions is None or PREDICTION_LABEL_COLUMN not in getattr(predictions, "columns", ()):
        return None
    import polars as pl

    frame = predictions if isinstance(predictions, pl.DataFrame) else pl.from_pandas(predictions)
    present = sorted(
        str(value) for value in frame.get_column(PREDICTION_LABEL_COLUMN).unique().drop_nulls()
    )
    if len(present) > 1:
        raise ValueError(f"prediction frame carries labels {present}, which is more than one")
    return present[0] if present else None


def _without_prediction_label(predictions, label: str | None):
    """返回用于度量 *predictions* 内容的数据框，其中不含生成该内容时所依据的 label。

    label 是注册表中已记录在父训练运行上的常量，因此它是关于数据框的信息，而非数据框本身的内容。这就是 `artifact_digest` 不包含该列的原因，也是此前记录的所有摘要在该列出现后仍保持有效的原因。`schema_json` 也必须与之保持一致：若记录的 schema 不包含该列，而写出的 parquet 却包含该列，那么在续跑或重放登记时重新读取并登记该制品，就会使其无法通过自身的不变性检查。

    如果数据框中声明的 label 与本次发布所依据的 label 冲突，则在此拒绝，而不是悄然移除该列，因为两者对拟合所依据的目标给出了不同说法。
    """
    from case_studies.utils.artifact_digest import PREDICTION_LABEL_COLUMN

    stated = _prediction_frame_label(predictions)
    if stated is None:
        return predictions
    if label and stated != label:
        raise ValueError(
            f"prediction frame carries label(s) ['{stated}'] and is being published as {label!r}"
        )
    import polars as pl

    if isinstance(predictions, pl.DataFrame):
        return predictions.drop(PREDICTION_LABEL_COLUMN)
    return predictions.drop(columns=[PREDICTION_LABEL_COLUMN])


def _with_prediction_label(predictions, label: str | None):
    """将 *label* 标记到已发布的预测数据框上，使其自身注明对应声明。

    覆盖率检查的范围由 label 的结果期限决定，而数据框没有记录生成它的 label；因此，调用方若将某个变体的预测与案例研究的主 label 比较，就可能得到一个幅度很小、看似合理但完全虚假的缺口——在 `crypto_perps_funding` 中相差两个交易时段；由于观测数据框是声明数据的子集，这种差异不会显现出来。发现这一问题后，`coverage.py` 已会拒绝自身 `label` 不一致的数据框，但它读取的这一列此前从未写入。

    在此写入该列，是因为所有模型族的发布都经过这一条路径；最后才写入，则是因为用于度量数据框的各项内容——覆盖率、`schema_json` 和制品摘要——都不包含该列。:func:`_without_prediction_label` 已移除调用方提供的任何同名列，并在其与本次发布所依据的 label 不一致时拒绝发布。
    """
    import polars as pl

    from case_studies.utils.artifact_digest import PREDICTION_LABEL_COLUMN

    if predictions is None or not label:
        return predictions
    if PREDICTION_LABEL_COLUMN in predictions.columns:
        present = sorted(
            str(value)
            for value in predictions.get_column(PREDICTION_LABEL_COLUMN).unique().drop_nulls()
        )
        if present and present != [label]:
            raise ValueError(
                f"prediction frame carries label(s) {present} and is being published as {label!r}"
            )
        return predictions
    return predictions.with_columns(pl.lit(label, dtype=pl.String).alias(PREDICTION_LABEL_COLUMN))


def _validate_prediction_dispersion(predictions, *, refuse: bool = True) -> None:
    """若任一折的预测分数尺度不合理，则拒绝该预测集。

    此处的界限有意设置得较宽。在九个生产注册表中的 8,090 个有限值折中，未归入失败组的最大值为 72.72。已知发散的折从 187.41 起，最高达到 9.22e39。秩相关无法发现此类问题，因为它对分数尺度不敏感。

    对声明了抽样缩减或预览层级的运行，``refuse`` 为 false。该比率比较分数尺度与标签尺度；只有拟合收敛后，它才能反映拟合情况。在此之前，分子由权重初始化和输入尺度决定，分母仅由标签决定，因此商反映的是标签的量级，而非模型的行为。CI 夹具中的序列预设会从 2,000 个窗口的样本中抽取一个含 2,048 个窗口的批次，并执行两次优化器步骤；这样的拟合不可能已经发散。八个案例研究能通过该检查，是因为其标签接近 1e-2，而不是因为拟合已经收敛。此类运行仍会计算并记录该比率，以便保留这一数值供查看；但不会因此拒绝运行。

    无论哪种情况，非有限分数都会被拒绝。此类失败与拟合进展到哪一步无关；无论由何种原因产生，NaN 分数都会破坏下游对该预测集的所有读取。
    """
    import math

    import polars as pl

    if not isinstance(predictions, pl.DataFrame):
        predictions = pl.from_pandas(predictions)

    fold_col = _detect_fold_col(predictions)
    y_true_col, y_score_col = _detect_score_cols(predictions)
    if fold_col is None or not {y_true_col, y_score_col}.issubset(predictions.columns):
        return

    typed = predictions.lazy().select(
        pl.col(fold_col).alias("fold"),
        pl.col(y_true_col).cast(pl.Float64, strict=False).alias("actual"),
        pl.col(y_score_col).cast(pl.Float64, strict=False).alias("score"),
    )
    fold_health = (
        typed.group_by("fold")
        .agg(
            pl.len().alias("n_total"),
            pl.col("score").is_finite().sum().alias("n_finite"),
        )
        .collect()
    )
    invalid_folds = []
    for row in fold_health.iter_rows(named=True):
        n_invalid = row["n_total"] - row["n_finite"]
        if n_invalid:
            invalid_folds.append(f"fold {row['fold']}: {n_invalid} non-finite score(s)")
    if invalid_folds:
        raise ValueError(
            "Refusing to register predictions with a non-finite fold: " + "; ".join(invalid_folds)
        )

    dispersion = (
        typed.filter(pl.col("actual").is_finite() & pl.col("score").is_finite())
        .group_by("fold")
        .agg(
            pl.len().alias("n"),
            pl.col("actual").std().alias("actual_std"),
            pl.col("score").std().alias("score_std"),
        )
        .collect()
    )

    violations = []
    for row in dispersion.iter_rows(named=True):
        actual_std = row["actual_std"]
        score_std = row["score_std"]
        if row["n"] < 2 or actual_std is None or actual_std <= 0 or score_std is None:
            continue
        ratio = float(score_std / actual_std)
        if not math.isfinite(ratio) or ratio > MAX_PREDICTION_STD_RATIO:
            violations.append(
                f"fold {row['fold']}: prediction dispersion ratio {ratio:.6g} "
                f"(score std {score_std:.6g} / target std {actual_std:.6g})"
            )

    if not violations:
        return
    detail = (
        f"the maximum allowed per-fold dispersion ratio is "
        f"{MAX_PREDICTION_STD_RATIO:g}: " + "; ".join(violations)
    )
    if not refuse:
        logger.warning(
            "Prediction dispersion exceeds the bound on a run that declared a reduction, so "
            "it is reported rather than refused; %s",
            detail,
        )
        return
    raise ValueError("Refusing to register predictions with a diverged fold; " + detail)


def clear_prediction_sets(
    case_study: str,
    training_hash: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
) -> dict[str, int]:
    """移除某个训练运行已有的预测数据及其派生项。

    强制重新训练会复用确定性的 training hash。先清理已有数据，可以防止替代运行中不存在的检查点重新混入基于注册表的排行榜。
    """
    if split not in VALID_PREDICTION_SPLITS:
        raise ValueError(f"invalid prediction split: {split!r}")
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        prediction_hashes = [
            row[0]
            for row in db.execute(
                "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ? AND split = ?",
                (training_hash, split),
            ).fetchall()
        ]
        if not prediction_hashes:
            return {"prediction_sets": 0, "backtest_runs": 0}

        placeholders = ",".join("?" for _ in prediction_hashes)
        backtest_hashes = [
            row[0]
            for row in db.execute(
                f"SELECT backtest_hash FROM backtest_runs "
                f"WHERE prediction_hash IN ({placeholders})",
                prediction_hashes,
            ).fetchall()
        ]
        if backtest_hashes:
            bt_placeholders = ",".join("?" for _ in backtest_hashes)
            db.execute(
                f"DELETE FROM backtest_paired_metrics WHERE challenger_hash IN ({bt_placeholders}) "
                f"OR benchmark_hash IN ({bt_placeholders})",
                (*backtest_hashes, *backtest_hashes),
            )
            db.execute(
                f"DELETE FROM cohort_metrics WHERE leader_hash IN ({bt_placeholders})",
                backtest_hashes,
            )
            db.execute(
                f"DELETE FROM backtest_fold_metrics WHERE backtest_hash IN ({bt_placeholders})",
                backtest_hashes,
            )
            db.execute(
                f"DELETE FROM backtest_metrics WHERE backtest_hash IN ({bt_placeholders})",
                backtest_hashes,
            )
            db.execute(
                f"DELETE FROM backtest_runs WHERE backtest_hash IN ({bt_placeholders})",
                backtest_hashes,
            )

        db.execute(
            f"DELETE FROM fold_metrics WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.execute(
            f"DELETE FROM prediction_metrics WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.execute(
            f"DELETE FROM prediction_coverage WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.execute(
            f"DELETE FROM prediction_sets WHERE prediction_hash IN ({placeholders})",
            prediction_hashes,
        )
        db.commit()
    finally:
        db.close()

    for backtest_hash in backtest_hashes:
        shutil.rmtree(_backtest_dir(case_dir, backtest_hash), ignore_errors=True)
    for prediction_hash in prediction_hashes:
        shutil.rmtree(_prediction_dir(case_dir, prediction_hash), ignore_errors=True)

    return {
        "prediction_sets": len(prediction_hashes),
        "backtest_runs": len(backtest_hashes),
    }


# ---------------------------------------------------------------------------
# 登记：训练运行
# ---------------------------------------------------------------------------


def register_training_run(
    case_study: str,
    spec: dict,
    *,
    entry_point: str | None = None,
    case_dir: Path | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    runtime_provenance: dict | None = None,
) -> str:
    """登记一个训练运行，并返回 training_hash。

    Parameters
    ----------
    case_study : str
        案例研究 ID（例如 "etfs"）。
    spec : dict
        用于确定身份的配置（会进行哈希）。至少须包含
        ``family``、``label`` 和 ``seed``。若省略 ``seed``，
        会自动填入 DEFAULT_SEED (42)。
    entry_point : str, optional
        生成此运行的 Notebook 或脚本路径。
    case_dir : Path, optional
        覆盖案例研究目录。
    started_at : str, optional
        训练开始时间的 ISO 时间戳。
    elapsed_s : float, optional
        此训练运行耗费的实际秒数。
    runtime_provenance : dict, optional
        单独于可移植哈希记录的执行环境信息。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    spec = _validate_spec(spec)
    t_hash = training_hash_from_spec(spec)
    spec_json_str = canonical_json(spec)
    # 在这里设置默认值，而不只在 `ResultsCatalog.register_training` 中设置，是因为本函数
    # 还有另外五个调用方，且它们都未提供该值。`started_at` 为 NULL 会使记录完全无法恢复
    # 时间信息：`elapsed_s` 之后由 `record_training_runtime` 填入；若运行未能执行到该处，
    # 它就会保持 NULL，而没有开始时间也就无从回退。根据 2026-09-05 当前 nasdaq 注册表的
    # 测量结果：13 条 linear 记录中有 13 条的两列均为 NULL，登记时间跨度为 3.1 秒。
    # 在所有先登记再拟合的路径中（即全部路径），登记身份的时间与开始工作时间相差不到几秒。
    started_at = started_at or _utc_now()

    # 检查位于两个分支之前，因为二者都是先写文件再插入记录：版本化分支写入不可变的
    # spec.json，旧分支则无条件写入同一文件。此检查必须在新版本的任何信息写入磁盘前拒绝。
    # 所有到达此处的路径都会在拟合前登记，因此拒绝不会耗费训练时间。
    vintage_db = _open_registry(case_dir)
    try:
        _enforce_input_artifact_vintage(vintage_db, spec)
    finally:
        vintage_db.close()

    if spec.get("identity_version") in SUPPORTED_IDENTITY_VERSIONS:
        identity_version = int(spec["identity_version"])
        tier = spec.get("execution_tier")
        if tier not in {"canonical", "preview"}:
            raise ValueError("versioned training spec requires execution_tier canonical or preview")
        db = _open_registry(case_dir)
        try:
            existing = db.execute(
                "SELECT spec_json, identity_version, execution_tier FROM training_runs "
                "WHERE training_hash = ?",
                (t_hash,),
            ).fetchone()
            if existing is not None:
                existing_spec = json.loads(existing[0])
                if project_training_identity(existing_spec) != project_training_identity(
                    spec
                ) or existing[1:] != (identity_version, tier):
                    raise ValueError(f"immutable training identity conflict for {t_hash}")
                spec_path = _training_dir(case_dir, t_hash) / "spec.json"
                try:
                    artifact_spec = json.loads(spec_path.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"immutable training spec artifact conflict for {t_hash}"
                    ) from exc
                if artifact_spec != existing_spec:
                    raise ValueError(f"immutable training spec artifact conflict for {t_hash}")
                return t_hash

            train_dir = _training_dir(case_dir, t_hash)
            spec_path = train_dir / "spec.json"
            if spec_path.exists():
                try:
                    orphaned_spec = json.loads(spec_path.read_text())
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"immutable training spec artifact conflict for {t_hash}"
                    ) from exc
                if orphaned_spec != spec:
                    raise ValueError(f"immutable training spec artifact conflict for {t_hash}")
            else:
                _atomic_save_json(spec_path, spec)
            if runtime_provenance is not None:
                runtime_path = train_dir / "runtime.json"
                if runtime_path.exists():
                    try:
                        orphaned_runtime = json.loads(runtime_path.read_text())
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ValueError(
                            f"immutable training runtime artifact conflict for {t_hash}"
                        ) from exc
                    if orphaned_runtime != runtime_provenance:
                        raise ValueError(
                            f"immutable training runtime artifact conflict for {t_hash}"
                        )
                else:
                    _atomic_save_json(runtime_path, runtime_provenance)
            try:
                db.execute(
                    """
                    INSERT INTO training_runs
                    (training_hash, family, label, config_name, spec_json, created_at,
                     git_commit, entry_point, started_at, elapsed_s, runtime_json,
                     identity_version, execution_tier)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t_hash,
                        spec["family"],
                        spec["label"],
                        spec.get("config_name"),
                        spec_json_str,
                        _utc_now(),
                        _git_hash(),
                        entry_point,
                        started_at,
                        elapsed_s,
                        canonical_json(runtime_provenance)
                        if runtime_provenance is not None
                        else None,
                        identity_version,
                        tier,
                    ),
                )
                db.commit()
            except Exception:
                db.rollback()
                raise
        finally:
            db.close()
        return t_hash

    # 写入 spec.json（权威身份制品）
    train_dir = _training_dir(case_dir, t_hash)
    _save_json(train_dir / "spec.json", spec)
    if runtime_provenance is not None:
        _save_json(train_dir / "runtime.json", runtime_provenance)

    # 插入数据库
    db = _open_registry(case_dir)
    try:
        db.execute(
            """
            INSERT OR REPLACE INTO training_runs
            (training_hash, family, label, config_name,
             spec_json, created_at, git_commit, entry_point,
             started_at, elapsed_s, runtime_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                t_hash,
                spec["family"],
                spec["label"],
                spec.get("config_name"),
                spec_json_str,
                _utc_now(),
                _git_hash(),
                entry_point,
                started_at,
                elapsed_s,
                canonical_json(runtime_provenance) if runtime_provenance is not None else None,
            ),
        )
        db.commit()
    finally:
        db.close()

    return t_hash


def record_training_runtime(
    case_study: str,
    training_hash: str,
    *,
    case_dir: Path | None = None,
    measured: dict,
) -> None:
    """在训练运行对应的记录中，登记该运行完成所耗费的资源。

    训练运行在拟合之前登记，因为必须先建立身份，才能将任何内容写入其名下。但拟合结束后，没有任何信息回写其耗费，因此当前路径生成的每一行 ``training_runs.elapsed_s`` 都是 NULL；对应数值只保存在运行的 ``runtime.json`` 中，而没有查询会读取该文件。若要依据记录的成本安排下一次运行——这正是 ``reference/case-study-runtimes.md`` 的用途——就需要此列。

    ``measured`` 保存资源测量结果：实际耗时秒数、CPU 秒数、实际使用的核心数和峰值常驻内存。由于 ``elapsed_s`` 是查询所需的值，因此将其单独存入一列；其余信息合并到 ``runtime_json`` 中。

    此记录旁边的 ``runtime.json`` 制品会有意保持不变。它记录运行的环境来源信息；相同身份再次登记时会逐字节比较该文件，因此若将测量结果写入其中，就会把合法的重跑变成身份冲突。
    """
    if not measured:
        return
    if case_dir is None:
        case_dir = _case_dir(case_study)
    elapsed = measured.get("elapsed_s")

    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT runtime_json FROM training_runs WHERE training_hash = ?",
            (training_hash,),
        ).fetchone()
        if row is None:
            raise ValueError(f"no training run registered for {training_hash}")
        try:
            runtime = json.loads(row[0]) if row[0] else {}
        except json.JSONDecodeError:
            runtime = {}
        if not isinstance(runtime, dict):
            runtime = {}
        # 将测量结果放入独立命名空间，避免与声明的来源字段冲突，也便于读取方区分运行声明的内容和运行实际耗费。
        resources = dict(runtime.get("resources") or {})
        resources.update(measured)
        runtime["resources"] = resources
        db.execute(
            "UPDATE training_runs SET elapsed_s = ?, runtime_json = ? WHERE training_hash = ?",
            (
                float(elapsed) if elapsed is not None else None,
                canonical_json(runtime),
                training_hash,
            ),
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def register_epoch_checkpoint(
    case_study: str,
    *,
    family: str,
    library: str,
    config_name: str,
    label: str,
    n_folds: int,
    n_epochs: int | None,
    best_epoch: int,
    ic_mean: float,
    predictions,
    extra_params: dict | None = None,
    learning_curves=None,
    feature_sets: list[str] | None = None,
    entry_point: str | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    prediction_split: str = "validation",
    checkpoint_interval: int | None = None,
    spec_extra_params: dict | None = None,
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    training_spec: dict | None = None,
) -> str:
    """共享的“每个 epoch 检查点对应一个配置”登记路径。

    供 ``tabular_dl`` 和 ``deep_learning`` 模型族使用。这两个模型族都会针对每个配置执行 walk-forward CV，在验证切片上评估各个保存检查点的 epoch，并将最佳检查点的预测作为一个 prediction_set 登记在由*配置的* n_epochs（而非发现的最佳 epoch）确定的 training_hash 之下。

    其他模型族使用各自的登记路径：
    - GBM 使用 ``register_gbm_result``（多检查点，并包含 fold_metrics.parquet 和 checkpoint_interval 哈希字段）。
    - Latent factor 模型通过 ``run_latent_factor_cv`` 内联调用 ``_register_model_predictions`` 登记（多模型、多 epoch）。
    - Causal DML 登记处理效应指标，而非 IC 预测。

    Parameters
    ----------
    case_study : str
        案例研究 ID（例如 "etfs"）。
    family : str
        模型族——必须为 "deep_learning" 或 "tabular_dl"。用于设置注册表的 ``family`` 列，并决定 ``build_training_spec`` 中模型族特定字段的填充方式。
    library : str
        用于训练模型的库（deep_learning 使用 "pytorch"，tabular_dl 使用 "tabm"）。若进入 FileNotFoundError 回退分支，该值会写入 ``spec["library"]``。
    config_name : str
        预设名称（例如 "lstm_h128"、"tabm_h256_m16"）。
    label : str
        目标 label（例如 "fwd_ret_21d"）。
    n_folds : int
        已执行的 CV 折数。
    n_epochs : int | None
        已配置的总训练预算（来自预设 YAML）。此值会纳入 training_hash，使哈希标识配置，而非训练结果。传入 None 可将其从哈希中省略（与历史上不含此字段的运行得到相同 training_hash）。
    best_epoch : int
        通过 early-stopping 评估发现的最佳检查点。仅用作 prediction_set 的 ``checkpoint_value``，绝不纳入 training_hash；因为相同配置和相同 seed 的两次运行原则上可能选出不同的最佳 epoch，但仍必须映射到相同的训练身份哈希。
    ic_mean : float
        最佳检查点预测的横截面 IC 均值。作为指标写入 prediction_set。
    predictions : pandas.DataFrame | polars.DataFrame
        验证切片上的最佳检查点预测。schema 参见 ``register_prediction_set``。
    extra_params : dict, optional
        仅在回退（找不到预设文件）分支中使用的参数：当 ``load_preset`` 会引发 ``FileNotFoundError`` 时，以此构建手工规格。若磁盘上找到预设文件，则忽略这些值——预设自身的参数具有权威性；若将 ``extra_params`` 加入主路径规格，就会改变现有 training_hashes。deep_learning 模型族用此参数携带仅供回退分支使用的 ``architecture`` 和 ``lookback`` 提示。
    learning_curves : polars.DataFrame, optional
        此配置逐 epoch 的 IC 曲线。通过 ``_save_parquet`` 写入 ``<training_dir>/learning_curves.parquet``（可处理 pl.Object 列）。
    feature_sets : list[str], optional
        覆盖规格中的 ``feature_sets`` 字段。``build_training_spec`` 中的默认值为 ``["financial", "model_based"]``。
    entry_point : str, optional
        用于追溯来源的 Notebook 标签。
    started_at : str, optional
        此配置开始训练时的 ISO 时间戳。
    elapsed_s : float, optional
        此配置训练所耗费的实际秒数。
    training_spec : dict, optional
        缓存查找使用的预构建身份。提供后，登记过程会校验其 family、config、label 和折数，并直接存储此规格，而不是重新构建。

    Returns
    -------
    str
        已登记运行的 ``training_hash``。
    """
    assert family in ("deep_learning", "tabular_dl"), (
        f"register_epoch_checkpoint: family must be 'deep_learning' or 'tabular_dl', got {family!r}"
    )

    if training_spec is not None:
        spec = dict(training_spec)
        expected_identity = {
            "family": family,
            "config_name": config_name,
            "label": label,
            "n_folds": n_folds,
        }
        mismatches = {
            key: (spec.get(key), value)
            for key, value in expected_identity.items()
            if spec.get(key) != value
        }
        if mismatches:
            raise ValueError(f"training_spec disagrees with registration inputs: {mismatches}")
    else:
        spec = None

    try:
        # 主路径：从磁盘加载的预设具有权威性。
        # 此处有意不传入 extra_params——否则会将 architecture/lookback 合并到
        # spec["params"] 中，从而改变 training_hash；历史运行已从磁盘预设中填充了
        # 自身的 params。
        if spec is None:
            spec = build_training_spec(
                family,
                config_name,
                label,
                n_folds=n_folds,
                n_epochs=n_epochs,
                feature_sets=feature_sets,
                checkpoint_interval=checkpoint_interval,
                extra_params=spec_extra_params,
            )
    except FileNotFoundError:
        # 未知 config_name 的回退路径（磁盘上没有对应预设）。
        spec = {
            "config_name": config_name,
            "family": family,
            "feature_sets": feature_sets or ["financial", "model_based"],
            "label": label,
            "library": library,
            "n_folds": n_folds,
            "params": {
                **(dict(extra_params) if extra_params else {}),
                **(dict(spec_extra_params) if spec_extra_params else {}),
            },
            "seed": 42,
        }
        if n_epochs is not None:
            spec["n_epochs"] = n_epochs

    t_hash = register_training_run(
        case_study,
        spec=spec,
        entry_point=entry_point,
        started_at=started_at,
        elapsed_s=elapsed_s,
    )

    # 使用 _save_parquet 保存学习曲线（可处理 pl.Object 列）。
    if (
        learning_curves is not None
        and hasattr(learning_curves, "height")
        and learning_curves.height > 0
    ):
        from .store import get_training_dir as _get_training_dir

        train_dir = _get_training_dir(case_study, spec)
        _save_parquet(train_dir / "learning_curves.parquet", learning_curves)

    register_prediction_set(
        case_study,
        t_hash,
        checkpoint_value=best_epoch,
        checkpoint_kind="epoch",
        split=prediction_split,
        predictions=predictions,
        metrics={"ic_mean": ic_mean},
        task_type=task_type,
        class_values=class_values,
        eval_col=eval_col,
        label=label,
    )
    return t_hash


# ---------------------------------------------------------------------------
# 登记：预测集
# ---------------------------------------------------------------------------


def _declared_label_buffer(case_study: str, label: str | None) -> str | None:
    """案例研究为 ``label`` 声明的持有期。"""
    if not label:
        return None
    try:
        from utils.artifact_specs import load_setup_config, resolve_label_buffer

        return resolve_label_buffer(case_study, label, load_setup_config(case_study))
    except Exception:  # noqa: BLE001 - 声明缺失不会导致登记失败
        return None


def _sibling_direction_labels(case_study: str, case_dir, label: str | None):
    """从 ``label`` 导出的二元方向标签；若无法加载，则返回 ``(None, None)``。

    用 AUC 评估回归模型，需要从同一收益率导出的方向标签；这种反向映射已由 ``labels.classification_eval_label`` 声明。若某个标签有两个以上的取值，则跳过而不将其折叠：``fwd_dir_8h_3c`` 含有中性区间，因此其中的 "up" 意为“超过该区间的上涨”，这与普通方向标签中的 "up" 代表不同事件；若把两者存到同一列，就会丢失这一区别。若案例研究同时声明了两种标签，则使用严格的二元标签。

    标签缺失或不可读取不会导致登记失败——AUC 只是次要指标，重要的是生成这些预测的运行本身。
    """
    if not label:
        return None, None
    try:
        import polars as pl

        from utils.modeling import get_direction_labels

        for name in get_direction_labels(case_study, label):
            path = case_dir / "labels" / f"{name}.parquet"
            if not path.exists():
                continue
            frame = pl.read_parquet(path)
            if name not in frame.columns:
                continue
            if frame.get_column(name).drop_nulls().n_unique() == 2:
                return frame, name
    except Exception as exc:  # noqa: BLE001
        logger.debug("no sibling direction label for %s/%s: %s", case_study, label, exc)
    return None, None


def register_prediction_set(
    case_study: str,
    training_hash: str,
    *,
    checkpoint_value: int | None = None,
    checkpoint_kind: str | None = None,
    split: str = "validation",
    predictions=None,
    metrics: dict[str, float | dict] | None = None,
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    label: str | None = None,
    case_dir: Path | None = None,
    expected_keys=None,
    allow_partial: bool = False,
    retiring: Sequence[str] = (),
) -> str:
    """登记一个预测集，并返回 prediction_hash。

    Parameters
    ----------
    case_study : str
        案例研究 ID。
    training_hash : str
        父训练运行的哈希。
    checkpoint_value : int, optional
        检查点编号（例如 150 棵树、50 个 epoch）。仅有最终结果时为 None。
    checkpoint_kind : str, optional
        检查点类型："tree_limit"、"epoch"、"final"。
    split : str
        "validation" 或 "holdout"。
    predictions : DataFrame, optional
        要保存为 parquet 的预测结果。
    metrics : dict, optional
        便捷参数：在同一次调用中登记的指标。键为指标名称，值为浮点数。
    task_type : str
        "regression" 或 "classification"。决定计算哪些指标。
    class_values : list, optional
        分类任务中排序后的唯一类别值（例如 [0, 1] 或 [-1, 0, 1]）。当 task_type="classification" 时必填。
    eval_col : str, optional
        对分类预测而言，该参数指定 ``predictions`` 中保存连续收益率的列名，二元/分类标签由此收益率导出。IC 以该列计算；AUC/accuracy/log_loss 使用二元标签。当 ``task_type="classification"`` 时必填。
    case_dir : Path, optional
        覆盖案例研究目录。
    retiring : sequence of str, optional
        仅适用于 ``split="holdout"``：操作人员允许从该窗口中退役的预测哈希。默认值为空；若窗口已包含另一配置的评估结果，则会拒绝本次评估。参见
        :func:`case_studies.utils.strategy_analysis.refuse_a_second_look`.
    """
    from .metrics import compute_prediction_fold_metrics

    if split not in VALID_PREDICTION_SPLITS:
        raise ValueError(
            f"prediction_split={split!r} is not one of {sorted(VALID_PREDICTION_SPLITS)}. "
            "Typo guard: papermill PREDICTION_SPLIT params are free-form strings; "
            f"only {sorted(VALID_PREDICTION_SPLITS)} produce valid pred_sets."
        )

    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        parent = db.execute(
            "SELECT identity_version, execution_tier, spec_json, config_name FROM training_runs "
            "WHERE training_hash = ?",
            (training_hash,),
        ).fetchone()
    finally:
        db.close()
    if parent is None:
        raise ValueError(f"unknown training_hash {training_hash}")
    identity_version, execution_tier, parent_spec_json, parent_config_name = parent

    # 一个 holdout 窗口只应有一次评估。此检查放在这里而非 Notebook 中，是因为问题在于注册表
    # 被要求保存什么，而且所有保存操作都会经过此调用：九个 holdout Notebook 中，五个各自实现
    # 了这项检查，另外四个则没有；这并非对那四个 Notebook 所作的判断——`fx_pairs` 现在就有
    # 两个代际落在同一窗口，登记时间相隔一周，而登记第二个代际的 Notebook 没有任何检查可触发。
    # 将保护逻辑复制到九个 Notebook 中，最终就只有五个 Notebook 具备这项保护。
    #
    # 重新登记本代际不属于重复查看，也不会被拒绝：`holdout_generations_to_retire` 不会将与
    # `this_generation` 相同的记录放入任何分组，因此 holdout Notebook 可以像其他阶段一样重跑。
    # 会被拒绝的是：不同配置，或同一运行的不同检查点，进入已经观测过的窗口。已记录的处理
    # 方式是删除较早的记录，因为通过注册表生命周期将其退役，能够留下曾进行第二次查看的记录；
    # 而这正是该拒绝机制要确保保留下来的事实。
    if split == "holdout":
        from case_studies.utils.strategy_analysis import (
            holdout_generations_to_retire,
            refuse_a_second_look,
        )

        refuse_a_second_look(
            holdout_generations_to_retire(
                case_dir,
                this_generation=(training_hash, (checkpoint_kind, checkpoint_value)),
            ),
            this_configuration=parent_config_name or "this run",
            this_training_hash=training_hash,
            checkpoint=(checkpoint_kind, checkpoint_value),
            retiring=retiring,
        )

    # 应在查找父记录之后检查，而非之前：分散度界限针对的是已收敛的拟合，只有父记录能说明
    # 本次运行是否声明自己属于此类。抽样缩减信息取自已登记的内容，而非调用方的说法。
    if predictions is not None:
        _validate_prediction_dispersion(
            predictions,
            refuse=not (
                str(execution_tier or "canonical") == "preview"
                or _sampling_reduced(parent_spec_json)
            ),
        )
    # 必须在覆盖率计算之前完成，而非之后。`schema_json` 记录传入数据框的数据类型，不变性检查
    # 会比较不同检查点的 schema；若之后才做规范化，就会把无时区的 schema 与带 UTC 时区的
    # parquet 并列存储，导致两个等价检查点仅因时区不同而被判为不一致。
    predictions = _timestamps_as_utc(predictions)
    # 在任何逻辑度量数据框之前解析并移除该列，这样覆盖率、`schema_json` 和制品摘要描述的
    # 都是同一内容：预测本身，不含生成它们所依据的 label。稍后的写入会重新加上此列。
    resolved_label = _resolved_prediction_label(
        case_study, training_hash, label, case_dir
    ) or _prediction_frame_label(predictions)
    predictions = _without_prediction_label(predictions, resolved_label)
    coverage = None
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        if predictions is None or expected_keys is None:
            raise ValueError(
                "versioned prediction registration requires predictions and expected_keys"
            )
        from .completeness import (
            evaluate_prediction_coverage,
            require_comparable_key_digests,
        )

        coverage = evaluate_prediction_coverage(expected_keys, predictions)
        if not coverage.complete and not allow_partial:
            raise ValueError(f"prediction coverage is partial: {coverage.as_dict()}")
        db = _open_registry(case_dir)
        try:
            existing_coverage = db.execute(
                """
                SELECT c.schema_json, c.expected_key_digest
                FROM prediction_coverage c
                JOIN prediction_sets p ON p.prediction_hash = c.prediction_hash
                WHERE p.training_hash = ? AND p.split = ?
                LIMIT 1
                """,
                (training_hash, split),
            ).fetchone()
        finally:
            db.close()
        if existing_coverage is not None:
            if existing_coverage[0] != coverage.schema_json:
                raise ValueError("prediction schema differs from an existing checkpoint")
            # 在下一层级也需要检查同一问题。若 key 的序列化方式发生变化，即使检查点的 keys 相同，
            # 其摘要也会与同级检查点不同；按资格条件对某训练运行的检查点分组时，就会将同一契约拆为
            # 两组，却没有任何信息说明原因。在这里拒绝，下一次序列化方式变化时才能报出具体原因，
            # 而不是让 Notebook 静默地错误分组。计算摘要时会传入实际参与摘要的 keys，因此，对于
            # 序列化格式标记加入前写入的记录，会通过重新计算摘要识别，而不是直接假定它属于旧格式。
            require_comparable_key_digests(
                (existing_coverage[1], coverage.expected_key_digest),
                what=f"training run {training_hash} at split {split!r}",
                expected_keys=expected_keys,
            )

    p_hash = prediction_hash_from_parts(
        training_hash,
        checkpoint_value,
        split,
        checkpoint_kind=checkpoint_kind,
        identity_version=identity_version,
    )

    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        assert coverage is not None
        import polars as pl

        from case_studies.utils.artifact_digest import published_prediction_digest

        normalized_predictions = (
            predictions if isinstance(predictions, pl.DataFrame) else pl.from_pandas(predictions)
        )
        # 已发布的数据框会注明自身 label；计算摘要时则不包含该列。注册表已将该列的常量值保存在
        # 父训练运行上，因此它是关于数据框的信息，而非其内容身份的一部分；排除该列，才能让
        # 整个项目中已记录的所有 `artifact_digest` 继续有效。上方的覆盖率和 `schema_json` 也在
        # 移除此列后的数据框上计算，原因相同，同时确保此处写入的制品再次读取时能通过自身的不变性检查。
        published_predictions = _with_prediction_label(normalized_predictions, resolved_label)
        prediction_artifact_digest = published_prediction_digest(normalized_predictions)
        pred_dir = _prediction_dir(case_dir, p_hash)
        pred_path = pred_dir / "predictions.parquet"
        temporary = pred_dir / f".predictions.{uuid.uuid4().hex}.tmp"
        db = _open_registry(case_dir)
        created_artifact = False
        try:
            existing = db.execute(
                "SELECT training_hash, checkpoint_value, checkpoint_kind, split "
                "FROM prediction_sets WHERE prediction_hash = ?",
                (p_hash,),
            ).fetchone()
            expected_row = (training_hash, checkpoint_value, checkpoint_kind, split)
            if existing is not None:
                if existing != expected_row:
                    raise ValueError(f"immutable prediction identity conflict for {p_hash}")
                if (
                    not pred_path.exists()
                    or published_prediction_digest(pl.read_parquet(pred_path))
                    != prediction_artifact_digest
                ):
                    raise ValueError(f"immutable prediction artifact conflict for {p_hash}")
                recorded_digest = db.execute(
                    "SELECT artifact_digest FROM prediction_coverage WHERE prediction_hash = ?",
                    (p_hash,),
                ).fetchone()
                if recorded_digest is None:
                    raise ValueError(f"prediction {p_hash} has no coverage record")
                if recorded_digest[0] not in (None, prediction_artifact_digest):
                    raise ValueError(f"immutable prediction digest conflict for {p_hash}")
                if recorded_digest[0] is None:
                    db.execute(
                        "UPDATE prediction_coverage SET artifact_digest = ? "
                        "WHERE prediction_hash = ? AND artifact_digest IS NULL",
                        (prediction_artifact_digest, p_hash),
                    )
                    db.commit()
            else:
                if pred_path.exists():
                    try:
                        orphaned_digest = published_prediction_digest(pl.read_parquet(pred_path))
                    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
                        raise ValueError(
                            f"immutable prediction artifact conflict for {p_hash}"
                        ) from exc
                    if orphaned_digest != prediction_artifact_digest:
                        raise ValueError(f"immutable prediction artifact conflict for {p_hash}")
                else:
                    _save_parquet(temporary, published_predictions)
                try:
                    db.execute(
                        """
                        INSERT INTO prediction_sets
                        (prediction_hash, training_hash, checkpoint_value, checkpoint_kind,
                         split, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (p_hash, *expected_row, _utc_now()),
                    )
                    values = coverage.as_dict()
                    values["artifact_digest"] = prediction_artifact_digest
                    columns = ", ".join(("prediction_hash", *values))
                    placeholders = ", ".join("?" for _ in range(len(values) + 1))
                    db.execute(
                        f"INSERT INTO prediction_coverage ({columns}) VALUES ({placeholders})",
                        (p_hash, *values.values()),
                    )
                    if metrics:
                        _upsert_wide_metrics(
                            db, "prediction_metrics", {"prediction_hash": p_hash}, metrics
                        )
                    pred_dir.mkdir(parents=True, exist_ok=True)
                    if not pred_path.exists():
                        os.replace(temporary, pred_path)
                        created_artifact = True
                    db.commit()
                except Exception:
                    db.rollback()
                    if created_artifact:
                        pred_path.unlink(missing_ok=True)
                    raise
        finally:
            temporary.unlink(missing_ok=True)
            db.close()
    else:
        # 保存预测结果
        if predictions is not None:
            import polars as pl

            pred_dir = _prediction_dir(case_dir, p_hash)
            frame = predictions if isinstance(predictions, pl.DataFrame) else None
            _save_parquet(
                pred_dir / "predictions.parquet",
                predictions
                if frame is None
                else _with_prediction_label(
                    frame, _resolved_prediction_label(case_study, training_hash, label, case_dir)
                ),
            )

        # 插入数据库
        db = _open_registry(case_dir)
        try:
            db.execute(
                """
                INSERT OR REPLACE INTO prediction_sets
                (prediction_hash, training_hash, checkpoint_value, checkpoint_kind,
                 split, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    p_hash,
                    training_hash,
                    checkpoint_value,
                    checkpoint_kind,
                    split,
                    _utc_now(),
                ),
            )

            if metrics:
                _upsert_wide_metrics(db, "prediction_metrics", {"prediction_hash": p_hash}, metrics)

            db.commit()
        finally:
            db.close()

    # 提供预测结果时，自动计算逐折指标
    if predictions is not None and _has_fold_column(predictions):
        try:
            fold_col = _detect_fold_col(predictions)
            assert fold_col is not None
            y_true_col, y_score_col = _detect_score_cols(predictions)
            prediction_columns = set(predictions.columns)
            metric_entity_col = "product" if "product" in prediction_columns else "symbol"
            resolved_label = _resolved_prediction_label(case_study, training_hash, label, case_dir)
            direction_frame, direction_name = (
                _sibling_direction_labels(case_study, case_dir, resolved_label)
                if task_type != "classification"
                else (None, None)
            )
            headline, fold_m = compute_prediction_fold_metrics(
                predictions,
                y_true_col=y_true_col,
                y_score_col=y_score_col,
                fold_col=fold_col,
                entity_col=metric_entity_col,
                task_type=task_type,
                class_values=class_values,
                eval_col=eval_col,
                label=resolved_label,
                label_buffer=_declared_label_buffer(case_study, resolved_label),
                direction_labels=direction_frame,
                direction_col=direction_name,
            )
            # 合并自动计算的汇总指标与调用方提供的指标
            merged = {**headline, **(metrics or {})}
            register_prediction_metrics(case_study, p_hash, merged, case_dir=case_dir)
            # 保存逐折指标
            register_fold_metrics(case_study, p_hash, fold_m, case_dir=case_dir)
        except Exception as exc:
            if identity_version in SUPPORTED_IDENTITY_VERSIONS:
                raise
            logger.warning("Could not compute fold metrics for %s: %s", p_hash, exc)

    return p_hash


def _has_fold_column(predictions) -> bool:
    """当且仅当预测数据框包含折列时返回 True。

    单折数据框（即 holdout 重新训练的结果，其中 ``fold_id`` 恒为 0）仍需使用 SSOT 指标路径：在 holdout 窗口上计算按日汇总的 IC 和 HAC 推断，才是标准的信号质量读数，不能只看逐折 ``ic_mean``。
    """
    fold_col = _detect_fold_col(predictions)
    return fold_col is not None


def _detect_fold_col(predictions) -> str | None:
    """检测折列名称（fold_id 或 fold）。"""
    cols = predictions.columns
    if "fold_id" in cols:
        return "fold_id"
    if "fold" in cols:
        return "fold"
    return None


def _detect_score_cols(predictions) -> tuple[str, str]:
    """根据列名检测 (y_true_col, y_score_col)。"""
    cols = set(predictions.columns)
    y_true = "y_true" if "y_true" in cols else "actual" if "actual" in cols else "y_true"
    y_score = (
        "y_score" if "y_score" in cols else "prediction" if "prediction" in cols else "y_score"
    )
    return y_true, y_score


# ---------------------------------------------------------------------------
# 登记：预测指标（独立）
# ---------------------------------------------------------------------------


def register_prediction_metrics(
    case_study: str,
    prediction_hash: str,
    metrics: dict[str, float | dict],
    *,
    case_dir: Path | None = None,
) -> None:
    """为已有预测集登记指标。

    Parameters
    ----------
    metrics : dict
        键为指标名称（例如 "ic_mean"、"ic_std"）。
        值为浮点数（标量）或字典（包含 "value" 键和额外详情）。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        _upsert_wide_metrics(
            db, "prediction_metrics", {"prediction_hash": prediction_hash}, metrics
        )
        db.commit()
    finally:
        db.close()


def register_fold_metrics(
    case_study: str,
    prediction_hash: str,
    fold_metrics: dict[int, dict[str, float]],
    *,
    case_dir: Path | None = None,
) -> None:
    """为预测集登记逐折指标。

    Parameters
    ----------
    fold_metrics : dict[int, dict[str, float]]
        外层键为 fold_id，内层键为指标名称，值为指标值。
        示例：{0: {"ic": 0.03, "rmse": 0.05}, 1: {"ic": 0.01, "rmse": 0.06}}
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    now = _utc_now()
    db = _open_registry(case_dir)
    try:
        for fold_id, metrics in fold_metrics.items():
            _upsert_wide_metrics(
                db,
                "fold_metrics",
                {"prediction_hash": prediction_hash, "fold_id": int(fold_id)},
                metrics,
                computed_at=now,
            )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：回测运行
# ---------------------------------------------------------------------------


def register_backtest_run(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    stage: str | None = None,
    returns=None,
    trades=None,
    fills=None,
    equity=None,
    portfolio_state=None,
    weights=None,
    metrics: dict[str, float | dict] | None = None,
    case_dir: Path | None = None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
) -> str:
    """登记一个回测运行，并返回 backtest_hash。

    Parameters
    ----------
    prediction_hash : str
        输入预测集的哈希。
    strategy_spec : dict
        用于确定身份的策略配置（会进行哈希）。
    stage : str, optional
        流水线阶段："signal"、"allocation"、"cost_sensitivity"、
        "risk_overlay"。若为 None，则根据 strategy_spec 内容推断。
    returns : DataFrame, optional
        要保存为 parquet 的每日组合收益。
    trades : DataFrame, optional
        要保存为 parquet 的交易日志（entry/exit/pnl/fees）。
    fills : DataFrame, optional
        要保存为 parquet 的逐笔成交执行记录（包含报价信息）。
    equity : DataFrame, optional
        Bar 级别的权益曲线 [timestamp, equity, return, drawdown, ...]。
    portfolio_state : DataFrame, optional
        Bar 级别的组合状态 [timestamp, equity, cash, gross_exposure, ...]。
    weights : DataFrame, optional
        要保存为 parquet 的目标权重 [timestamp, symbol, weight]。
    metrics : dict, optional
        便捷参数：在同一次调用中登记的指标。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    if stage is None:
        stage = _infer_stage(strategy_spec, case_dir=case_dir, prediction_hash=prediction_hash)

    identity_version = strategy_spec.get("identity_version")
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        db = _open_registry(case_dir)
        try:
            ancestry = db.execute(
                """
                SELECT t.execution_tier, c.status
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                LEFT JOIN prediction_coverage c ON c.prediction_hash = p.prediction_hash
                WHERE p.prediction_hash = ?
                """,
                (prediction_hash,),
            ).fetchone()
        finally:
            db.close()
        if ancestry is None or ancestry[1] != "complete":
            raise ValueError("backtest requires complete prediction coverage")
        requested_tier = strategy_spec.get("execution_tier", "canonical")
        if requested_tier not in {"canonical", "preview"}:
            raise ValueError("backtest execution_tier must be canonical or preview")
        if ancestry[0] != requested_tier:
            raise ValueError("backtest execution tier conflicts with prediction ancestry")

    b_hash = backtest_hash_from_parts(
        prediction_hash, strategy_spec, identity_version=identity_version
    )
    stored_strategy_spec = dict(strategy_spec)
    stored_strategy_spec.pop("_runtime_backtest_config", None)
    spec_json_str = canonical_json(stored_strategy_spec)
    existing_strategy_spec: dict | None = None
    existing_backtest = False
    bt_dir = _backtest_dir(case_dir, b_hash)
    spec_path = bt_dir / "spec.json"

    db = _open_registry(case_dir)
    try:
        existing = db.execute(
            "SELECT prediction_hash, spec_json, "
            "EXISTS(SELECT 1 FROM backtest_metrics m WHERE m.backtest_hash = ?), "
            "artifact_digests_json FROM backtest_runs WHERE backtest_hash = ?",
            (b_hash, b_hash),
        ).fetchone()
    finally:
        db.close()
    if existing is not None:
        existing_backtest = True
        existing_spec = json.loads(existing[1] or "{}")
        if identity_version in SUPPORTED_IDENTITY_VERSIONS:
            same_identity = canonical_json(
                _hashable_strategy_spec(existing_spec)
            ) == canonical_json(_hashable_strategy_spec(strategy_spec))
            if existing[0] != prediction_hash or not same_identity:
                raise ValueError(f"immutable backtest identity conflict for {b_hash}")
        existing_strategy_spec = existing_spec
        if spec_path.is_file():
            try:
                artifact_spec = json.loads(spec_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}") from exc
            artifact_spec.pop("_runtime_backtest_config", None)
            if canonical_json(artifact_spec) != canonical_json(existing_spec):
                raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}")
        import polars as pl

        from case_studies.utils.artifact_digest import value_digest

        artifact_values = {
            "daily_returns.parquet": returns,
            "trades.parquet": trades,
            "fills.parquet": fills,
            "equity.parquet": equity,
            "portfolio_state.parquet": portfolio_state,
            "weights.parquet": weights,
        }
        for filename, value in artifact_values.items():
            if value is None:
                continue
            new_frame = value if isinstance(value, pl.DataFrame) else pl.from_pandas(value)
            existing_path = _backtest_dir(case_dir, b_hash) / filename
            if existing_path.exists() and value_digest(
                pl.read_parquet(existing_path)
            ) != value_digest(new_frame):
                raise ValueError(f"immutable backtest artifact conflict for {b_hash}")
        existing_returns = _backtest_dir(case_dir, b_hash) / "daily_returns.parquet"
        try:
            recorded_digests = json.loads(existing[3] or "")
        except (json.JSONDecodeError, TypeError):
            recorded_digests = None
        digests_valid = (
            isinstance(recorded_digests, dict) and "daily_returns.parquet" in recorded_digests
        )
        if digests_valid:
            for filename, expected_digest in recorded_digests.items():
                path = existing_returns.parent / filename
                if not path.is_file() or value_digest(pl.read_parquet(path)) != expected_digest:
                    digests_valid = False
                    break
        if (
            identity_version in SUPPORTED_IDENTITY_VERSIONS
            and existing_returns.exists()
            and existing[2]
            and digests_valid
        ):
            return b_hash

    # 写入 spec.json
    expected_artifact_spec = (
        existing_strategy_spec if existing_strategy_spec is not None else stored_strategy_spec
    )
    if spec_path.exists():
        try:
            artifact_spec = json.loads(spec_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}") from exc
        artifact_spec.pop("_runtime_backtest_config", None)
        if canonical_json(artifact_spec) != canonical_json(expected_artifact_spec):
            raise ValueError(f"immutable backtest spec artifact conflict for {b_hash}")
    else:
        _save_json(
            spec_path,
            expected_artifact_spec,
        )

    import polars as pl

    from case_studies.utils.artifact_digest import value_digest

    artifact_values = {
        "daily_returns.parquet": returns,
        "trades.parquet": trades,
        "fills.parquet": fills,
        "equity.parquet": equity,
        "portfolio_state.parquet": portfolio_state,
        "weights.parquet": weights,
    }
    for filename, value in artifact_values.items():
        if value is None:
            continue
        frame = value if isinstance(value, pl.DataFrame) else pl.from_pandas(value)
        path = bt_dir / filename
        if path.exists() and value_digest(pl.read_parquet(path)) != value_digest(frame):
            raise ValueError(f"immutable backtest artifact conflict for {b_hash}")

    # 保存收益
    if returns is not None and not (
        existing_backtest and (bt_dir / "daily_returns.parquet").exists()
    ):
        _save_parquet(bt_dir / "daily_returns.parquet", returns)

    # 保存交易日志
    if trades is not None and not (existing_backtest and (bt_dir / "trades.parquet").exists()):
        _save_parquet(bt_dir / "trades.parquet", trades)

    # 保存逐笔成交执行记录
    if fills is not None and not (existing_backtest and (bt_dir / "fills.parquet").exists()):
        _save_parquet(bt_dir / "fills.parquet", fills)

    # 保存 bar 级别的权益曲线
    if equity is not None and not (existing_backtest and (bt_dir / "equity.parquet").exists()):
        _save_parquet(bt_dir / "equity.parquet", equity)

    # 保存 bar 级别的组合状态
    if portfolio_state is not None and not (
        existing_backtest and (bt_dir / "portfolio_state.parquet").exists()
    ):
        _save_parquet(bt_dir / "portfolio_state.parquet", portfolio_state)

    # 保存目标权重
    if weights is not None and not (existing_backtest and (bt_dir / "weights.parquet").exists()):
        _save_parquet(bt_dir / "weights.parquet", weights)

    artifact_digests = {
        path.name: value_digest(pl.read_parquet(path)) for path in sorted(bt_dir.glob("*.parquet"))
    }
    if "daily_returns.parquet" not in artifact_digests:
        raise ValueError("registered backtest has no daily-returns artifact")
    artifact_digests_json = canonical_json(artifact_digests)

    # 补充处理：如果调用方尚未预先计算不确定性，则在此根据每日收益内联计算逐个回测的不确定性。
    # 规范回测路径（case_studies.utils.backtest_runner.run_backtest）已通过
    # compute_portfolio_metrics 填充不确定性，因此只有绕过该路径的调用方才会进入此分支。
    # 这可以捕获一类 CI 数据陈旧问题：代码路径写入了点估计，却没有写入不确定性指标包。
    needs_uncertainty = returns is not None and (metrics is None or "sharpe_se_lo" not in metrics)
    if needs_uncertainty:
        assert returns is not None
        from case_studies.utils.uncertainty import (
            compute_backtest_uncertainty,
            periods_per_year_from_setup,
        )

        try:
            ppy = periods_per_year_from_setup(case_study)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            logger.warning(
                "periods_per_year_from_setup failed for %s; defaulting to 252: %s",
                case_study,
                exc,
            )
            ppy = 252
        try:
            uncertainty = compute_backtest_uncertainty(
                returns,
                periods_per_year=ppy,
                case_study=case_study,
            )
        except Exception as exc:
            logger.warning(
                "compute_backtest_uncertainty failed for %s/%s: %s",
                case_study,
                b_hash,
                exc,
            )
            uncertainty = {}
        if uncertainty:
            metrics = dict(metrics) if metrics else {}
            metrics.update(uncertainty)
            if "n_periods" not in metrics:
                n = returns.height if hasattr(returns, "height") else len(returns)
                metrics["n_periods"] = float(n)

    # 插入数据库时不替换已有的父记录。下方的指标 UPSERT 只更新本次提供的列，并保留已有汇总指标和逐折数据。
    db = _open_registry(case_dir)
    try:
        if identity_version in SUPPORTED_IDENTITY_VERSIONS:
            existing = db.execute(
                "SELECT prediction_hash, spec_json FROM backtest_runs WHERE backtest_hash = ?",
                (b_hash,),
            ).fetchone()
            if existing is not None:
                existing_spec = json.loads(existing[1] or "{}")
                same_identity = canonical_json(
                    _hashable_strategy_spec(existing_spec)
                ) == canonical_json(_hashable_strategy_spec(strategy_spec))
                if existing[0] != prediction_hash or not same_identity:
                    raise ValueError(f"immutable backtest identity conflict for {b_hash}")
                stored_digest_json = db.execute(
                    "SELECT artifact_digests_json FROM backtest_runs WHERE backtest_hash = ?",
                    (b_hash,),
                ).fetchone()[0]
                if stored_digest_json not in (None, artifact_digests_json):
                    raise ValueError(f"immutable backtest artifact digest conflict for {b_hash}")
        db.execute(
            """
            INSERT OR IGNORE INTO backtest_runs
            (backtest_hash, prediction_hash, spec_json, stage, created_at, git_commit,
             started_at, elapsed_s, artifact_digests_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                b_hash,
                prediction_hash,
                spec_json_str,
                stage,
                _utc_now(),
                _git_hash(),
                started_at,
                elapsed_s,
                artifact_digests_json,
            ),
        )
        db.execute(
            "UPDATE backtest_runs SET artifact_digests_json = ? "
            "WHERE backtest_hash = ? AND artifact_digests_json IS NULL",
            (artifact_digests_json, b_hash),
        )

        if metrics:
            _upsert_wide_metrics(db, "backtest_metrics", {"backtest_hash": b_hash}, metrics)

        db.commit()
    finally:
        db.close()

    return b_hash


# ---------------------------------------------------------------------------
# 登记：回测指标（独立）
# ---------------------------------------------------------------------------


def register_backtest_metrics(
    case_study: str,
    backtest_hash: str,
    metrics: dict[str, float | dict],
    *,
    case_dir: Path | None = None,
) -> None:
    """为已有回测运行登记指标。"""
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        _upsert_wide_metrics(db, "backtest_metrics", {"backtest_hash": backtest_hash}, metrics)
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：回测逐折指标
# ---------------------------------------------------------------------------


def register_backtest_fold_metrics(
    case_study: str,
    backtest_hash: str,
    fold_metrics: dict[int, dict[str, float]],
    *,
    case_dir: Path | None = None,
) -> None:
    """登记逐折回测指标（每个 CV 折的 Sharpe、max_dd 等）。

    Parameters
    ----------
    fold_metrics : dict[int, dict[str, float]]
        外层键为 fold_id，内层键为指标名称，值为指标值。
        示例：{0: {"sharpe": 0.5, "max_drawdown": -0.1}, 1: {...}}
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    now = _utc_now()
    db = _open_registry(case_dir)
    try:
        for fold_id, metrics in fold_metrics.items():
            _upsert_wide_metrics(
                db,
                "backtest_fold_metrics",
                {"backtest_hash": backtest_hash, "fold_id": int(fold_id)},
                metrics,
                computed_at=now,
            )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：配对自助法比较（挑战者与基线）
# ---------------------------------------------------------------------------


def register_paired_metrics(
    case_study: str,
    challenger_hash: str,
    benchmark_hash: str,
    metrics: dict[str, float],
    *,
    benchmark_kind: str | None = None,
    periods_per_year: int | None = None,
    case_dir: Path | None = None,
) -> None:
    """登记挑战者与基线之间的配对自助法比较指标。

    ``metrics`` 是以下函数返回的字典：
    :func:`case_studies.utils.uncertainty.compute_paired_uncertainty`.
    ``benchmark_kind`` 可以是 ``"equal_weight"``、``"signal_leader"``、
    ``"cost_sensitivity_leader"`` 或调用方自定义的标签。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    columns = (
        "challenger_hash, benchmark_hash, benchmark_kind, periods_per_year, "
        "bootstrap_block_length, bootstrap_n, sharpe_diff, sharpe_diff_ci95_lo, "
        "sharpe_diff_ci95_hi, ret_diff, ret_diff_ci95_lo, ret_diff_ci95_hi, "
        "max_dd_diff, max_dd_diff_ci95_lo, max_dd_diff_ci95_hi, info_ratio, "
        "info_ratio_ci95_lo, info_ratio_ci95_hi, prob_challenger_wins, p_value, "
        "computed_at"
    )
    placeholders = ", ".join(["?"] * 21)

    def _f(key: str) -> float | None:
        v = metrics.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def _i(v: Any) -> int | None:
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    row = (
        challenger_hash,
        benchmark_hash,
        benchmark_kind,
        periods_per_year,
        _i(metrics.get("bootstrap_block_length")),
        _i(metrics.get("bootstrap_n")),
        _f("sharpe_diff"),
        _f("sharpe_diff_ci95_lo"),
        _f("sharpe_diff_ci95_hi"),
        _f("ret_diff"),
        _f("ret_diff_ci95_lo"),
        _f("ret_diff_ci95_hi"),
        _f("max_dd_diff"),
        _f("max_dd_diff_ci95_lo"),
        _f("max_dd_diff_ci95_hi"),
        _f("info_ratio"),
        _f("info_ratio_ci95_lo"),
        _f("info_ratio_ci95_hi"),
        _f("prob_challenger_wins"),
        _f("p_value"),
        _utc_now(),
    )

    update_clause = ", ".join(
        f"{col.strip()} = excluded.{col.strip()}"
        for col in columns.split(",")
        if col.strip() not in {"challenger_hash", "benchmark_hash"}
    )
    db = _open_registry(case_dir)
    try:
        db.execute(
            f"INSERT INTO backtest_paired_metrics ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(challenger_hash, benchmark_hash) DO UPDATE SET {update_clause}",
            row,
        )
        db.commit()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：选择偏差分析组指标（cohort_metrics 表）
# ---------------------------------------------------------------------------


# 身份列和元数据列由调用方通过其他参数提供；每个分析组的 ``metrics`` 字典中其他所有
# 键都是裸的 cohort_metrics 列名（与 ``compute_cohort_metrics`` 返回的扁平字典一致）。
_COHORT_META_COLS = ("leader_hash", "k_variants", "periods_per_year", "computed_at")


def register_cohort_metrics(
    case_study: str,
    cohorts: list[dict],
    *,
    prune_dangling: bool = True,
    replace_all: bool = False,
    case_dir: Path | None = None,
) -> int:
    """将选择偏差分析组记录持久化到 ``cohort_metrics``。

    ``cohorts`` 中的每一项都是一个字典，包含 ``cohort_type``、``stage``、
    ``label``、``family`` 和 ``metrics`` 键。最后一项是
    :func:`case_studies.utils.uncertainty.compute_cohort_metrics` 返回的扁平字典，
    包含 ``leader_hash``、``k_variants``、``periods_per_year`` 以及
    DSR / RAS / reality-check / PBO 列。记录以
    ``(cohort_type, stage, label, family)`` 身份为键（与
    ``idx_cohort_unique`` 相符）；若已存在该身份的记录，则将其替换。

    设置 ``replace_all`` 时，会在同一事务中先清空案例研究的分析组表，再插入提供的完整快照。这样可以移除资格规则变更后不再符合条件的身份。

    设置 ``prune_dangling``（默认值）时，写入后会移除 ``leader_hash`` 已无法对应到 ``backtest_runs`` 记录的分析组行，从而避免重新运行后领先者变更，却留下过时的领先者记录。

    返回清理的悬空记录数。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)

    db = _open_registry(case_dir)
    try:
        if replace_all:
            db.execute("DELETE FROM cohort_metrics")
        for c in cohorts:
            metrics = dict(c["metrics"])  # 复制一份——下方会弹出元数据键
            leader_hash = metrics.pop("leader_hash")
            k_variants = metrics.pop("k_variants")
            ppy = metrics.pop("periods_per_year")
            computed_at = metrics.pop("computed_at", None) or _utc_now()

            cohort_type = c["cohort_type"]
            stage = c.get("stage")
            label = c["label"]
            family = c.get("family")

            cols = [
                "cohort_type",
                "stage",
                "label",
                "family",
                "leader_hash",
                "k_variants",
                "periods_per_year",
                "computed_at",
            ]
            vals: list[object] = [
                cohort_type,
                stage,
                label,
                family,
                leader_hash,
                k_variants,
                ppy,
                computed_at,
            ]
            for k, v in metrics.items():
                cols.append(k)
                vals.append(v)

            # 在身份索引上显式采用 REPLACE 语义（DELETE + INSERT）。
            db.execute(
                """
                DELETE FROM cohort_metrics
                WHERE cohort_type = ?
                  AND COALESCE(stage, '') = COALESCE(?, '')
                  AND label = ?
                  AND COALESCE(family, '') = COALESCE(?, '')
                """,
                (cohort_type, stage, label, family),
            )
            placeholders = ",".join("?" * len(vals))
            db.execute(
                f"INSERT INTO cohort_metrics ({','.join(cols)}) VALUES ({placeholders})",
                vals,
            )

        n_pruned = 0
        if prune_dangling:
            cur = db.execute(
                "DELETE FROM cohort_metrics "
                "WHERE leader_hash NOT IN (SELECT backtest_hash FROM backtest_runs)"
            )
            n_pruned = cur.rowcount or 0
        db.commit()
        return n_pruned
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 登记：因果 DML 运行（专用 causal_runs 表）
# ---------------------------------------------------------------------------


def declare_causal_supersedes(
    case_study: str,
    causal_hash: str,
    *,
    supersedes_hash: str,
    label: str,
    tier: str = "canonical",
    case_dir: Path | None = None,
) -> None:
    """记录身份 *causal_hash* 使哪个旧身份退役，而无需重新拟合。

    修复流程需要此函数。若注册表中存在两个未声明关系的身份，可通过重新登记较新的身份并指明较旧身份来修复；重新登记会生成相同哈希，因此拟合结果会从缓存读取，不会再次执行写入。本函数只允许填写一次，并按登记路径相同的方式校验：若前置身份本身已不是当前身份，则拒绝记录。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    db = _open_registry(case_dir)
    try:
        row = db.execute(
            "SELECT supersedes_hash FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
        ).fetchone()
        # 这是作者唯一需要手动调用的函数，会输入从 `CausalResult.one` 错误信息中复制的哈希。若缺少
        # 此检查，哈希被截断或写错时，下方的 UPDATE 就会匹配到零行、提交并返回 None；这样修复流程会
        # 报告成功，但该 label 仍会解析到两个身份。
        if row is None:
            raise ValueError(
                f"no causal run {causal_hash!r} in {case_study}'s registry, so there is "
                f"nothing to declare a predecessor for. Check the hash against "
                f"`SELECT causal_hash FROM causal_runs WHERE label = '{label}'`."
            )
        stored = row[0]
        if stored is not None:
            if stored != supersedes_hash:
                raise ValueError(
                    f"causal run {causal_hash} already declares it supersedes {stored}; "
                    f"it cannot also supersede {supersedes_hash}"
                )
            return
        _enforce_causal_supersedes(
            db,
            causal_hash=causal_hash,
            label=label,
            tier=tier,
            supersedes_hash=supersedes_hash,
            is_repair=True,
        )
        db.execute(
            "UPDATE causal_runs SET supersedes_hash = ? WHERE causal_hash = ?",
            (supersedes_hash, causal_hash),
        )
        db.commit()
    finally:
        db.close()


def check_causal_supersedes(
    case_study: str,
    causal_hash: str,
    *,
    label: str,
    tier: str,
    supersedes_hash: str | None,
    case_dir: Path | None = None,
) -> None:
    """提前引发 :func:`register_causal_run` 在拟合后才会引发的异常。

    它所包装的拒绝逻辑是正确的，应继续保留；问题只在于触发时机。每当 ``case_studies/utils/causal.py`` 改动时，因果身份都会变化，因为解析后的规格包含整个文件的哈希；因此，共享解析器的一次普通编辑，就会使所有使用它的案例研究为其 label 登记第二个身份。随后运行会无法命中缓存，耗费完整的 DML 拟合及每一次 placebo 重拟合，最后在写入时因未指明前置身份而被拒绝——按当前机器的速度，这需要一小时，才能得知一个本可在第一折开始前由注册表指出的哈希。

    这里直接调用写入时使用的规则，而不另行重述。若这项决定“哪些内容可以写入、哪些运行值得启动”的条件存在两份实现，两者一旦不一致，就会拒绝原本可以登记的运行，或启动一项最终无法登记的运行。两者唯一不可避免且无害的差异是：拟合期间其他写入方可能更改注册表，因此通过此处检查并不保证最终写入一定成功。``register_causal_run`` 仍是最终依据。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    db = _open_registry(case_dir)
    try:
        _enforce_causal_supersedes(
            db,
            causal_hash=causal_hash,
            label=label,
            tier=tier,
            supersedes_hash=supersedes_hash,
            is_repair=db.execute(
                "SELECT 1 FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
            ).fetchone()
            is not None,
        )
    finally:
        db.close()


def _enforce_causal_supersedes(
    db,
    *,
    causal_hash: str,
    label: str,
    tier: str,
    supersedes_hash: str | None,
    is_repair: bool = False,
) -> None:
    """同一 label 的第二个规范身份必须注明它将使哪个旧身份退役。

    若没有此声明，注册表就会包含两条记录，读取方无法决定使用哪一条，``CausalResult.one`` 也会一直拒绝读取。不能以最近记录作为回退方案：快速重拟合时 ``created_at`` 可能相同，而且这会成为一个其余部分完全通过规格寻址的注册表中唯一的时间优先规则。因此，与变更总体时一样，身份替代链由人明确声明。

    在此处拒绝而非等到读取时才拒绝，才能及时修复。读取发生在下游 Notebook 中，可能已是数小时之后，届时无法知道是哪次运行引入了歧义。

    ``is_repair`` 允许修复已经损坏的注册表。新拟合必须确保恰好有一个身份仍为当前身份，因为它有责任产生这种状态。但无法通过串联已有记录做到这一点：若有三个身份被搁置，每条声明之后仍会有两个当前身份；若要求每一步都只留下一个，就会陷入死锁——中间记录会因最新身份仍有效而被拒绝，最新记录又会因中间身份仍有效而被拒绝。修复步骤可以先减少当前身份数量，而不必一次完成整个修复；读取方的错误信息仍会列出剩余记录。
    """
    stored = (
        db.execute(
            "SELECT supersedes_hash FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
        ).fetchone()
        or (None,)
    )[0]
    if supersedes_hash is not None and stored == supersedes_hash:
        # 重新登记已包含这一确切声明的记录不会改变任何内容，因此必须允许，否则接入此逻辑的 Notebook
        # 第二次运行时就不再具有幂等性。下方检查原本会拒绝这种情况：前置身份已由该行自身的关系边退役，
        # 因而不再属于当前身份集合，并会显示为 "not a current identity ... Current: none"。
        return
    if stored is not None and supersedes_hash is not None:
        # 一列只能保存一条关系边，因此一条记录不能使两个身份退役。本逻辑保护的 INSERT 使用
        # COALESCE，会保留已存值并静默丢弃新值；declare_causal_supersedes 也会拒绝同一情况。
        # 两条路径回答的是同一个问题，必须作出相同判断，否则是否报告矛盾将取决于作者碰巧调用了哪条路径。
        raise ValueError(
            f"causal run {causal_hash} already declares it supersedes {stored}; "
            f"it cannot also supersede {supersedes_hash}"
        )
    if causal_hash in causal_identities_retired(db, label=label):
        # 重现一个已退役的身份本身不会改变状态，但它所携带的声明仍须校验。否则，作者从旧 checkout
        # 从旧工作副本重现 A 时，若 SUPERSEDES_CAUSAL 仍指向 B（也就是使 A 退役的运行），就会让两条记录都处于退役状态；
        # 读取方会解析到零个身份，却没有任何提示。这比本逻辑要防止的双身份状态更糟。
        if supersedes_hash is not None and supersedes_hash != stored:
            raise ValueError(
                f"causal run {causal_hash} is already retired by a later identity, and "
                f"declaring that it supersedes {supersedes_hash} would retire that one too. "
                f"It carries {stored or 'no declaration'}; re-register without SUPERSEDES_CAUSAL."
            )
        return
    others = current_causal_identities(db, label=label, tier=tier, exclude=causal_hash)
    if supersedes_hash is not None:
        if supersedes_hash == causal_hash:
            raise ValueError(f"causal run {causal_hash} cannot supersede itself")
        if supersedes_hash not in others:
            raise ValueError(
                f"causal run {causal_hash} declares it supersedes {supersedes_hash}, which is "
                f"not a current {tier} identity for {label!r}. Current: {others or 'none'}"
            )
        remaining = [other for other in others if other != supersedes_hash]
        if remaining and not is_repair:
            # 一列只能保存一条关系边，因此单条声明只能使一条记录退役。
            # 若一个*新*身份仅使多个身份中的一个退役，写入就会成功，但该 label 仍然像之前一样无法解析，
            # 且没有任何提示——失败会重新延后到下游 Notebook；在写入时声明身份链，正是为了避免此情况。
            # 先修复，再拟合。
            raise ValueError(
                f"causal run {causal_hash} retires {supersedes_hash}, but {remaining} would "
                f"still be current for {label!r}, so a reader still resolves to "
                f"{len(remaining) + 1}. Chain the rows that already exist first: each "
                "declares the one before it, oldest to newest."
            )
        return
    if others:
        raise ValueError(
            f"registering {causal_hash} would leave {len(others) + 1} current {tier} causal "
            f"identities for {label!r}, and a reader resolves a label to exactly one. Name the "
            f"one this run retires: set SUPERSEDES_CAUSAL to "
            f"{others[0] if len(others) == 1 else others}"
        )


def register_causal_run(
    case_study: str,
    causal_hash: str,
    *,
    label: str,
    treatment: str,
    confounders_json: str,
    embargo: int | None,
    n_folds: int | None,
    n_obs: int,
    dml_effect: float,
    dml_se_hac: float,
    covariance_type: str | None = None,
    p_value_hac: float | None,
    naive_effect: float | None,
    confounding_bias_pct: float | None,
    refutation_p: float | None,
    refutation_n_successful: int | None = None,
    refutation_placebo_json: str | None = None,
    refutation_placebo_t_json: str | None = None,
    refutation_frozen_fraction: float | None = None,
    spec_json: str,
    notebook: str | None,
    started_at: str | None,
    elapsed_s: float | None,
    supersedes_hash: str | None = None,
    case_dir: Path | None = None,
) -> None:
    """将一个因果 DML 运行持久化到 ``causal_runs``。

    因果 DML 估计结果存放在独立表中，因为预测结果完整性契约（例如 ``ic_mean`` 非空）不适用于处理效应估计。调用方在上游计算规格和结果字段；本函数负责将记录写入 SQL 表。

    ``supersedes_hash`` 指明本次运行要使哪个规范身份退役；若同一 label 已存在一个规范身份，再登记第二个而不提供该值就会被拒绝。拒绝正是此处的目的：``CausalResult.one`` 要求每个 label 恰好有一个当前身份，因此未声明关系的重拟合会使注册表处于读取方无法解析的状态；写入时会静默产生这一状态，另一个 Notebook 到读取时才会明确报错。这与 ``official_populations`` 的规则一致：以已有名称登记变更后的总体时，必须注明它替代的哈希。
    """
    if case_dir is None:
        case_dir = _case_dir(case_study)
    import json

    spec = json.loads(spec_json) or {}
    version = spec.get("identity_version")
    immutable = version in SUPPORTED_IDENTITY_VERSIONS
    db = _open_registry(case_dir)
    try:
        _enforce_causal_supersedes(
            db,
            causal_hash=causal_hash,
            label=label,
            tier=str(spec.get("execution_tier", "canonical")),
            supersedes_hash=supersedes_hash,
            # 已存在的记录不代表一次新拟合，因此此调用是在串联已有记录，而非负责确保该 label 可解析的写入。
            is_repair=db.execute(
                "SELECT 1 FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
            ).fetchone()
            is not None,
        )
        comparable_columns = (
            "label",
            "treatment",
            "confounders_json",
            "embargo",
            "n_folds",
            "n_obs",
            "dml_effect",
            "dml_se_hac",
            "covariance_type",
            "p_value_hac",
            "naive_effect",
            "confounding_bias_pct",
            "refutation_p",
            "refutation_n_successful",
            "refutation_frozen_fraction",
            "spec_json",
            "notebook",
        )
        existing = db.execute(
            f"SELECT {', '.join(comparable_columns)} FROM causal_runs WHERE causal_hash = ?",
            (causal_hash,),
        ).fetchone()
        existing_supersedes = (
            db.execute(
                "SELECT supersedes_hash FROM causal_runs WHERE causal_hash = ?", (causal_hash,)
            ).fetchone()
            or (None,)
        )[0]
        expected = (
            label,
            treatment,
            confounders_json,
            embargo,
            n_folds,
            n_obs,
            dml_effect,
            dml_se_hac,
            covariance_type,
            p_value_hac,
            naive_effect,
            confounding_bias_pct,
            refutation_p,
            refutation_n_successful,
            refutation_frozen_fraction,
            spec_json,
            notebook,
        )
        if immutable and existing is not None:
            # 在某列出现之前写入的记录会在该列保存 NULL；之后填入该值不构成冲突，因为运行本身没有变化，
            # 只是注册表当时还没有位置记录这一事实。若将其视为冲突，升级后就无法重新登记完全相同的结果——
            # 这相当于做了一次修复，强制重新拟合却没有改变任何数值。
            #
            # 只有迁移新增的列会以这种方式填充。其他可比较列允许为空，与 schema 无关：当反驳检验成功的
            # placebo 数量不足时，refutation_p 为 None；因此后续运行若得到该值，就是真正发生了变化，仍须
            # 判定为冲突。仅凭 NULL 就填充，会覆盖不可变记录，并在此过程中刷新其执行来源信息。
            stored = list(existing)
            backfilled_positions: set[int] = set()
            for position, value in enumerate(expected):
                if comparable_columns[position] not in MIGRATION_BACKFILLED_COLUMNS:
                    continue
                if stored[position] is None and value is not None:
                    stored[position] = value
                    backfilled_positions.add(position)
            backfilled = bool(backfilled_positions)
            if tuple(stored) != expected:
                # 排除该列是因为它已被填充，而非因为列名。迁移列中已存值非 NULL 时——例如记录约定将 1000
                # 改为 998，或重新登记时传入 None 而原记录保存了 10——这都是真实差异；若按名称排除该列，
                # 就会抛出不含任何信息的异常。这个空错误消息与本分支此前已从另一条路径修复的问题相同。
                conflicting = [
                    name
                    for position, (name, was, now) in enumerate(
                        zip(comparable_columns, existing, expected, strict=True)
                    )
                    if was != now and position not in backfilled_positions
                ]
                raise ValueError(
                    f"immutable causal result conflict for {causal_hash}: "
                    f"{', '.join(conflicting)} would change"
                )
            if supersedes_hash is not None and existing_supersedes is None:
                db.execute(
                    "UPDATE causal_runs SET supersedes_hash = ? WHERE causal_hash = ?",
                    (supersedes_hash, causal_hash),
                )
                db.commit()
            if not backfilled:
                return
        # 使用 ON CONFLICT DO UPDATE，而非 INSERT OR REPLACE——与 register_paired_metrics 一致，
        # 可避免隐式 DELETE 触发外键级联，并丢失原始 created_at 时间戳。
        db.execute(
            """
            INSERT INTO causal_runs (
                causal_hash, label, treatment, confounders_json, embargo,
                n_folds, n_obs, dml_effect, dml_se_hac, covariance_type, p_value_hac,
                naive_effect, confounding_bias_pct, refutation_p,
                refutation_n_successful, refutation_placebo_json,
                refutation_placebo_t_json,
                refutation_frozen_fraction,
                spec_json, notebook, started_at, elapsed_s, git_commit,
                supersedes_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(causal_hash) DO UPDATE SET
                label=excluded.label,
                treatment=excluded.treatment,
                confounders_json=excluded.confounders_json,
                embargo=excluded.embargo,
                n_folds=excluded.n_folds,
                n_obs=excluded.n_obs,
                dml_effect=excluded.dml_effect,
                dml_se_hac=excluded.dml_se_hac,
                -- Plain, not COALESCE: it is in `comparable_columns`, so an immutable
                -- row has already had it backfilled or matched. The
                -- `refutation_frozen_fraction` shape.
                covariance_type=excluded.covariance_type,
                p_value_hac=excluded.p_value_hac,
                naive_effect=excluded.naive_effect,
                confounding_bias_pct=excluded.confounding_bias_pct,
                refutation_p=excluded.refutation_p,
                refutation_n_successful=excluded.refutation_n_successful,
                -- Fill-once, like supersedes_hash. A row registered before this column
                -- existed carries NULL, and a re-registration that recomputes the draws
                -- should fill it; one that does not must not erase them.
                refutation_placebo_json=COALESCE(
                    excluded.refutation_placebo_json, causal_runs.refutation_placebo_json
                ),
                -- Fill-once for the same reason, and separately: a row whose p-value was
                -- computed on raw thetas, before the t-statistic correction, has no t-scale
                -- draws to recover, so NULL here is what distinguishes it from a corrected
                -- one. Erasing a filled value would lose that distinction.
                refutation_placebo_t_json=COALESCE(
                    excluded.refutation_placebo_t_json, causal_runs.refutation_placebo_t_json
                ),
                -- Plain, not COALESCE: this column is in `comparable_columns`, so by the
                -- time the UPDATE runs the value either matched the stored one or was
                -- backfilled into it. That is the `refutation_n_successful` shape, not the
                -- `refutation_placebo_json` one, which is fill-once because nothing
                -- compares it.
                refutation_frozen_fraction=excluded.refutation_frozen_fraction,
                spec_json=excluded.spec_json,
                notebook=excluded.notebook,
                started_at=excluded.started_at,
                elapsed_s=excluded.elapsed_s,
                git_commit=excluded.git_commit,
                -- Fill-once, matching the UPDATE above. A re-registration that
                -- passes no declaration must not clobber one that was made: the row
                -- it retired would go live again and the reader would see two.
                -- Reachable through the migration backfill path, which skips the
                -- early return.
                supersedes_hash=COALESCE(excluded.supersedes_hash, causal_runs.supersedes_hash)
            WHERE causal_runs.label IS NOT excluded.label
               OR causal_runs.treatment IS NOT excluded.treatment
               OR causal_runs.confounders_json IS NOT excluded.confounders_json
               OR causal_runs.embargo IS NOT excluded.embargo
               OR causal_runs.n_folds IS NOT excluded.n_folds
               OR causal_runs.n_obs IS NOT excluded.n_obs
               OR causal_runs.dml_effect IS NOT excluded.dml_effect
               OR causal_runs.dml_se_hac IS NOT excluded.dml_se_hac
               OR causal_runs.covariance_type IS NOT excluded.covariance_type
               OR causal_runs.p_value_hac IS NOT excluded.p_value_hac
               OR causal_runs.naive_effect IS NOT excluded.naive_effect
               OR causal_runs.confounding_bias_pct IS NOT excluded.confounding_bias_pct
               OR causal_runs.refutation_p IS NOT excluded.refutation_p
               OR causal_runs.refutation_n_successful IS NOT excluded.refutation_n_successful
               OR causal_runs.refutation_frozen_fraction
                   IS NOT excluded.refutation_frozen_fraction
               OR causal_runs.spec_json IS NOT excluded.spec_json
               OR causal_runs.notebook IS NOT excluded.notebook
               OR (excluded.supersedes_hash IS NOT NULL
                   AND causal_runs.supersedes_hash IS NOT excluded.supersedes_hash)
            """,
            (
                causal_hash,
                label,
                treatment,
                confounders_json,
                embargo,
                n_folds,
                n_obs,
                dml_effect,
                dml_se_hac,
                covariance_type,
                p_value_hac,
                naive_effect,
                confounding_bias_pct,
                refutation_p,
                refutation_n_successful,
                refutation_placebo_json,
                refutation_placebo_t_json,
                refutation_frozen_fraction,
                spec_json,
                notebook,
                started_at,
                elapsed_s,
                _git_hash(),
                supersedes_hash,
                _utc_now(),
            ),
        )
        db.commit()
    finally:
        db.close()
