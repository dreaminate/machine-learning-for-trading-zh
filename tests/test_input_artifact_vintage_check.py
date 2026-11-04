"""版本预检只报告登记时会被拒绝的状态。

这两种结果都重要，原因也不同。若检查器从不报告冲突，就会出现 ml4t/agent-workspace#1123 所述的情况：只有运行停止时才会发出警告。若它将每个不同版本都报告为冲突，那么在重新生成制品属于常规且已声明操作的仓库中，检查器便毫无用处：例如 `us_equities_panel` 当前的 `model_based` 就包含两个版本，且已有声明使较旧版本退役。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from scripts.check_input_artifact_vintage import check_case_study, main

CASE_STUDY = "vintage_fixture"
LABEL = "fwd_ret_1d"


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _registry(
    db_path: Path, *, artifact_shas: dict[str, str], supersessions=(), extra_runs=()
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE training_runs (training_hash TEXT, family TEXT, label TEXT, spec_json TEXT)"
    )
    con.execute(
        "CREATE TABLE artifact_supersessions "
        "(artifact_name TEXT, sha256 TEXT, supersedes_sha256 TEXT)"
    )
    spec = {
        "label": LABEL,
        "computation": {
            "input_data_spec": {
                "artifacts": {
                    name: {"sha256": sha, "size": 1} for name, sha in artifact_shas.items()
                }
            }
        },
    }
    con.execute(
        "INSERT INTO training_runs VALUES (?,?,?,?)", ("hash-1", "gbm", LABEL, json.dumps(spec))
    )
    for training_hash, family, run_spec in extra_runs:
        con.execute(
            "INSERT INTO training_runs VALUES (?,?,?,?)",
            (training_hash, family, LABEL, json.dumps(run_spec)),
        )
    for name, sha, supersedes in supersessions:
        con.execute("INSERT INTO artifact_supersessions VALUES (?,?,?)", (name, sha, supersedes))
    con.commit()
    con.close()


    # 该版本规则不会读取的两种结构，直接取自现有注册表而非虚构：2026-09-11 的 etfs latent_factors 和 deep_learning 运行。
LATENT_SPEC = {
    "label": LABEL,
    "computation": {
        "input_data_spec": {
            "files": [
                {"role": "financial", "sha256": "sha256:" + "a" * 64},
                {"role": "label", "sha256": "sha256:" + "b" * 64},
            ],
            "input_digest": "sha256:" + "c" * 64,
            "version": "v2",
        }
    },
}
DEEP_LEARNING_SPEC = {
    "label": LABEL,
    "computation": {
        "input_data_spec": {
            "input_data_spec": {"artifacts": {"financial": {"sha256": "d" * 64, "size": 1}}},
            "lookback": 60,
            "max_train_sequences": 0,
        }
    },
}


@pytest.fixture
def artifacts_root(tmp_path: Path) -> Path:
    root = tmp_path / "case_studies"
    features = root / CASE_STUDY / "features"
    labels = root / CASE_STUDY / "labels"
    features.mkdir(parents=True)
    labels.mkdir(parents=True)
    (features / "financial.parquet").write_bytes(b"financial-v1")
    (features / "model_based.parquet").write_bytes(b"model-based-v2")
    (labels / f"{LABEL}.parquet").write_bytes(b"label-v1")
    return root


def _on_disk(root: Path) -> dict[str, str]:
    base = root / CASE_STUDY
    return {
        "financial": _sha256_of(base / "features" / "financial.parquet"),
        "model_based": _sha256_of(base / "features" / "model_based.parquet"),
        "label": _sha256_of(base / "labels" / f"{LABEL}.parquet"),
    }


def _statuses(findings) -> dict[str, str]:
    return {f.artifact: f.status for f in findings}


def test_a_registry_fitted_on_what_is_on_disk_reports_current(artifacts_root):
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=_on_disk(artifacts_root))

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings) == {
        "financial": "current",
        "model_based": "current",
        "label": "current",
    }
    assert not any(f.is_failure for f in findings)


def test_a_regenerated_artifact_with_no_declaration_is_reported(artifacts_root):
    """2026-09-10 尚未作出声明时 `us_equities_panel/06_linear` 的状态。"""
    shas = _on_disk(artifacts_root) | {"model_based": "0" * 64}
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=shas)

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings)["model_based"] == "undeclared"
    failure = next(f for f in findings if f.is_failure)
    assert failure.pinned == ("0" * 64,)
    assert failure.on_disk == _on_disk(artifacts_root)["model_based"]
    assert "declare_artifact_supersession" in failure.detail
    assert main(["--case-study", CASE_STUDY, "--artifacts-root", str(artifacts_root)]) == 1


def test_a_declared_supersession_makes_the_second_vintage_legitimate(artifacts_root):
    disk = _on_disk(artifacts_root)
    retired = "0" * 64
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(
        db,
        artifact_shas=disk | {"model_based": retired},
        supersessions=[("model_based", disk["model_based"], retired)],
    )

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    # 该运行只固定了已退役的 sha，因此磁盘上的版本不在固定集合中；正因为有这项声明，它才不构成冲突。该版本并非“当前”版本：没有运行基于磁盘上的文件拟合，若称其为当前版本，就会在 --quiet 下掩盖替代关系。
    assert not any(f.is_failure for f in findings)
    assert _statuses(findings)["model_based"] == "accepted_replacement"
    detail = next(f for f in findings if f.artifact == "model_based").detail
    assert "no run for this label was fitted on the file now on disk" in detail
    assert main(["--case-study", CASE_STUDY, "--artifacts-root", str(artifacts_root)]) == 0


def test_two_pinned_vintages_are_only_superseded_when_a_declaration_retires_the_other(
    artifacts_root,
):
    """仅有两个 sha 并不能证明旧版本已退役，因此无论何种情况，该规则都不作提示。"""
    disk = _on_disk(artifacts_root)
    other = "0" * 64
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    second = {
        "label": LABEL,
        "computation": {
            "input_data_spec": {"artifacts": {"model_based": {"sha256": other, "size": 1}}}
        },
    }
    _registry(db, artifact_shas=disk, extra_runs=[("hash-2", "gbm", second)])

    mixed = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)
    assert _statuses(mixed)["model_based"] == "mixed"
    assert not any(f.is_failure for f in mixed)

    _registry(
        db,
        artifact_shas=disk,
        extra_runs=[("hash-2", "gbm", second)],
        supersessions=[("model_based", disk["model_based"], other)],
    )
    retired = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)
    assert _statuses(retired)["model_based"] == "superseded"


def test_the_two_shapes_that_used_to_be_unchecked_are_now_checked(artifacts_root):
    """从预检角度说明 ml4t/agent-workspace#1137 的改动。

    这两种规格此前各自会被标记为 `unchecked`，因为 `_input_artifact_shas` 只读取 `computation.input_data_spec.artifacts`，不会读取其他结构。因此，九个现有注册表中的 119 次已登记运行既未在登记时经过版本校验，也未经过此预检。该规则现在会读取全部三种结构，因此两种规格都会产生常规的逐制品检查结果，两个模型家族也都不会再被标记为 unchecked。

    此处断言具体检查结果，而非只断言没有未检查项：如果扩展规则后让 `_input_artifact_shas` 更快地返回 `{}`，同样会清空 unchecked 列表，表面看起来也一样。
    """
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(
        db,
        artifact_shas=_on_disk(artifacts_root),
        extra_runs=[
            ("hash-latent", "latent_factors", LATENT_SPEC),
            ("hash-dl", "deep_learning", DEEP_LEARNING_SPEC),
        ],
    )

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert not [f for f in findings if f.status == "unchecked"]
    # latent 规格固定的 `financial` 为 a...a、`label` 为 b...b；序列规格固定的 `financial` 为 d...d；这些值都与磁盘上的文件不同。现在会报告这些差异；latent 一侧会去掉 `sha256:` 前缀，因此其固定值可以和其他模型家族记录的相同摘要进行比较。
    pinned = {sha for f in findings for sha in f.pinned}
    assert {"a" * 64, "b" * 64, "d" * 64} <= pinned


def test_a_spec_carrying_none_of_the_three_shapes_is_still_reported(artifacts_root):
    """必须保留 unchecked 类别触发的能力。

    读取全部三种结构后，现有注册表中没有记录会触发此类别；若该类别无法触发，整个检查就失去了意义，因为它会将全部运行都无法读取的注册表报告为完全正常。因此，若规格没有将输入记录在规则会检查的位置，仍须计数并指出该规格。
    """
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(
        db,
        artifact_shas=_on_disk(artifacts_root),
        extra_runs=[
            (
                "hash-opaque",
                "some_future_family",
                {"label": LABEL, "computation": {"input_data_spec": {"digest": "x" * 64}}},
            )
        ],
    )

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)
    unchecked = {f.artifact: f.detail for f in findings if f.status == "unchecked"}

    assert set(unchecked) == {"some_future_family"}
    assert "no artifact shas recorded" in unchecked["some_future_family"]
    # 只报告，不视为致命错误：登记流程会接受此类运行；若预检比其所预览的规则更严格，就会拒绝实际能够登记的链。
    assert not any(f.is_failure for f in findings)


def test_an_artifact_the_registry_pins_and_disk_lacks_is_reported_not_ignored(artifacts_root):
    shas = _on_disk(artifacts_root) | {"model_based": "0" * 64}
    (artifacts_root / CASE_STUDY / "features" / "model_based.parquet").unlink()
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=shas)

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings)["model_based"] == "absent"


def test_an_artifact_name_that_cannot_be_located_is_reported_not_skipped(artifacts_root):
    """对于尚未检查的内容仍返回通过，正是此类缺陷。"""
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=_on_disk(artifacts_root) | {"latent_files": "0" * 64})

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings)["latent_files"] == "unresolved"
    assert "unchecked" in next(f for f in findings if f.artifact == "latent_files").detail
