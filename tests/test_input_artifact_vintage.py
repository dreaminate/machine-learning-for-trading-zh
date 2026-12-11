"""A training run may not join a population fitted on a different vintage of its inputs.

A training run pins each input artifact by whole-file sha256 and then fits on whatever is on
disk, and until this guard nothing compared the two. Regenerate a stage-03 or stage-04
artifact and the next run registers against a vintage no prior member of the population was
fitted under, silently, and the mixture is found later by comparing the registry to the disk
by hand - if at all.

Measured across the nine production registries on 2026-09-07, before the guard existed:
`fx_pairs` holds 138 training runs pinning one `model_based` sha, and **zero** of them match
the file on disk. That state is safe only for as long as nobody runs a modelling notebook in
that worktree, and nothing enforced it.

"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from case_studies.utils.registry.registration import (
    declare_artifact_supersession,
    register_training_run,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _spec(*, model_based: str, config_name: str = "ridge_default", label: str = "fwd_ret_21d"):
    """七种生产者中的六种所构建的已解析训练规格形态。

    ``config_name`` 也会改变参与哈希的模型参数：训练身份由计算内容决定。若第二次运行仅配置名称不同，它仍会解析为相同哈希，并从注册表中读取，而不会登记为新运行。
    """
    return {
        "identity_version": 2,
        "execution_tier": "canonical",
        "family": "linear",
        "label": label,
        "seed": 42,
        "config_name": config_name,
        "computation": {
            "feature_names": ["momentum"],
            "model": {"class": "Ridge", "config": config_name},
            "input_data_spec": {
                "schema_version": 1,
                "artifacts": {
                    "financial": {"sha256": "f" * 64, "size": 11},
                    "label": {"sha256": "1" * 64, "size": 12},
                    "model_based": {"sha256": model_based, "size": 13},
                },
                "fingerprint": model_based[:16],
            },
        },
    }


def _registered(case_dir: Path) -> int:
    with closing(sqlite3.connect(case_dir / "run_log" / "registry.db")) as db:
        return db.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]


def test_a_run_on_the_registered_vintage_registers(tmp_path: Path) -> None:
    """对照情况：保护条件不会阻止使用磁盘上的制品进行拟合。"""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    register_training_run(
        "etfs", _spec(model_based=SHA_A, config_name="ridge_wide"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 2


def test_a_run_on_a_regenerated_artifact_is_refused(tmp_path: Path) -> None:
    """复现缺陷：第二次运行使用了第一次从未拟合过的文件版本。"""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)

    with pytest.raises(ValueError, match="model_based") as raised:
        register_training_run(
            "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
        )

    # 消息必须同时指出两个 sha，因为作者接下来要判断此次重新生成是否有意为之，而这一点可通过磁盘上的文件版本确认。
    assert SHA_A in str(raised.value)
    assert SHA_B in str(raised.value)
    assert _registered(tmp_path) == 1, "the refusal must leave no row behind"


def test_the_refusal_lands_before_anything_is_written(tmp_path: Path) -> None:
    """系统会在拟合前拒绝，因此不会将新版本相关内容写入磁盘。

    `register_training_run` 会先在训练目录下写入不可变的 `spec.json`，然后再插入记录。若保护条件在此之后执行，被拒绝的运行就会留下孤立的制品目录，下一次登记时会将其读为冲突规格。
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    before = sorted(p.name for p in (tmp_path / "run_log" / "training").iterdir())

    with pytest.raises(ValueError, match="model_based"):
        register_training_run(
            "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
        )

    assert sorted(p.name for p in (tmp_path / "run_log" / "training").iterdir()) == before


def test_a_declared_supersession_lets_the_new_vintage_register(tmp_path: Path) -> None:
    """有意替代制品是合法操作，因此拒绝行为设有覆盖方式。"""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 2


def test_a_declaration_naming_an_unregistered_sha_is_refused(tmp_path: Path) -> None:
    """前序版本若输入有误，不得记录成已解除阻止的版本。

    作者会手动调用此函数，并从错误消息中复制哈希；这也是 `declare_causal_supersedes` 会校验前序版本的原因。
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="nothing to supersede"):
        declare_artifact_supersession(
            "etfs", "model_based", sha256=SHA_B, supersedes_sha256="c" * 64, case_dir=tmp_path
        )


def test_a_declaration_does_not_wave_through_a_third_vintage(tmp_path: Path) -> None:
    """声明指定了一个 sha，因此只会使该版本退役，不影响其他版本。

    若没有此约束，覆盖方式就会变成附带哈希的绕过路径：只需声明一次，之后同一制品每次重新生成都能未经检查地登记。
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )

    with pytest.raises(ValueError, match="model_based"):
        register_training_run(
            "etfs", _spec(model_based="c" * 64, config_name="ridge_deep"), case_dir=tmp_path
        )


def test_a_second_regeneration_registers_on_a_declared_chain(tmp_path: Path) -> None:
    """对已重新生成的制品再次生成，即重复执行同一操作。

    作者只能声明 C 替代 B：A 已经将 B 列为后续版本，而 `declare_artifact_supersession` 会拒绝为同一 sha 声明第二个后续版本，因此不能声明 C -> A。但总体中仍保留着基于 A 拟合的运行记录——声明只会使某个版本对后续运行退役，不会删除使用过它的运行——因此，沿一条边读取记录时，会要求补充一条无法声明的关系，错误消息也正是指出了这一点。
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )

    sha_c = "c" * 64
    declare_artifact_supersession(
        "etfs", "model_based", sha256=sha_c, supersedes_sha256=SHA_B, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=sha_c, config_name="ridge_deep"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 3


def test_a_chain_does_not_retire_a_vintage_outside_it(tmp_path: Path) -> None:
    """对照情况：沿祖先关系追溯，而不作假定。未声明的 sha 仍会被拒绝。"""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    declare_artifact_supersession(
        "etfs", "model_based", sha256=SHA_B, supersedes_sha256=SHA_A, case_dir=tmp_path
    )
    register_training_run(
        "etfs", _spec(model_based=SHA_B, config_name="ridge_wide"), case_dir=tmp_path
    )
    # `d` 替代 `c`，但没有任何运行曾使用 c 拟合；因此它不会使总体中的任何版本退役，读取该文件的运行仍会加入混用两个版本的总体。
    register_training_run(
        "etfs", _spec(model_based="c" * 64, label="fwd_ret_5d"), case_dir=tmp_path
    )
    declare_artifact_supersession(
        "etfs", "model_based", sha256="d" * 64, supersedes_sha256="c" * 64, case_dir=tmp_path
    )
    with pytest.raises(ValueError, match="model_based"):
        register_training_run(
            "etfs", _spec(model_based="d" * 64, config_name="ridge_deep"), case_dir=tmp_path
        )


def test_another_label_is_compared_against_its_own_runs(tmp_path: Path) -> None:
    """按标签逐一比较，因为每个 `label` 都对应不同的文件。

    `labels/<label>.parquet` 会以制品名称 `label` 登记，因此若跨标签比较，每个新标签的首次运行都会因其标签制品与前一个标签不同而遭拒。
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)

    other = _spec(model_based=SHA_A, label="fwd_ret_5d")
    other["computation"]["input_data_spec"]["artifacts"]["label"] = {"sha256": "2" * 64, "size": 9}
    register_training_run("etfs", other, case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def _latent_spec(*, model_based: str, config_name: str = "pca_5", prefix: str = "sha256:"):
    """The shape the latent adapter records: a `files` list of {role, sha256}.

    The `sha256:` prefix is the adapter's own, and it is what made these look like a
    different contract rather than the same one written differently.
    """
    spec = _spec(model_based=model_based, config_name=config_name)
    spec["family"] = "latent_factors"
    spec["computation"]["input_data_spec"] = {
        "schema_version": 1,
        "files": [
            {"role": "financial", "sha256": f"{prefix}{'f' * 64}"},
            {"role": "label", "sha256": f"{prefix}{'1' * 64}"},
            {"role": "model_based", "sha256": f"{prefix}{model_based}"},
        ],
    }
    return spec


def _sequence_spec(*, model_based: str, config_name: str = "tcn_default"):
    """`deep_learning` 记录的结构：`mds.input_lineage` 多嵌套了一层。

    `case_studies/utils/deep_learning.py` 会将载荷构建为 `{"input_data_spec": mds.input_lineage, ...}`，因此制品映射位于 `computation.input_data_spec.input_data_spec.artifacts`。这是嵌套层级出错，而非约定不同；因此有 77 次运行未受保护条件校验。
    """
    spec = _spec(model_based=model_based, config_name=config_name)
    spec["family"] = "deep_learning"
    spec["computation"]["input_data_spec"] = {
        "input_data_spec": spec["computation"]["input_data_spec"],
        "lookback": 32,
    }
    return spec


def test_a_latent_run_on_the_registered_vintage_registers(tmp_path: Path) -> None:
    """`files` 结构的对照情况：会去掉前缀，而不是将其纳入比较。"""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    register_training_run("etfs", _latent_spec(model_based=SHA_A), case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_a_latent_run_on_a_regenerated_artifact_is_refused(tmp_path: Path) -> None:
    """What reading the `files` shape changes. This registered silently before: `_input_artifact_shas` read
    `artifacts` only, returned an empty mapping for a `files` spec, and the guard returns
    early on an empty mapping - so 42 latent runs were vintage-checked by nothing."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _latent_spec(model_based=SHA_B), case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_an_unprefixed_files_sha_compares_the_same(tmp_path: Path) -> None:
    """该前缀仅用于表示形式，因此没有前缀也不能让运行免于拒绝校验。"""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _latent_spec(model_based=SHA_B, prefix=""), case_dir=tmp_path)


def test_a_sequence_run_on_the_registered_vintage_registers(tmp_path: Path) -> None:
    """嵌套结构的对照情况。"""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    register_training_run("etfs", _sequence_spec(model_based=SHA_A), case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_a_sequence_run_on_a_regenerated_artifact_is_refused(tmp_path: Path) -> None:
    """The other unread shape, and the larger one: 77 deep_learning runs."""
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _sequence_spec(model_based=SHA_B), case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_a_sequence_run_is_what_a_later_run_is_compared_against(tmp_path: Path) -> None:
    """能够读取某种结构，只完成了覆盖它的一半。

    若扩展读取逻辑后仍未写入可供比较的信息，总体就仍然没有受到校验，因为 `_registered_artifact_shas` 会通过同一函数构建后续运行所比较的集合。因此，关键在于验证这一方向：先登记一次序列运行，再拒绝与其使用不同版本制品的普通运行。
    """
    register_training_run("etfs", _sequence_spec(model_based=SHA_A), case_dir=tmp_path)
    with pytest.raises(ValueError, match="model_based"):
        register_training_run("etfs", _spec(model_based=SHA_B), case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_the_latent_eval_label_role_is_compared_against_the_other_families(
    tmp_path: Path,
) -> None:
    """无论读取逻辑扩展到何种范围，对同一制品使用两个名称都不会被检查。

    保护条件按名称逐一比较。latent 适配器的 `files` 列表将评估标签称为 `evaluation_label`，而 gbm、linear 和 tabular_dl 将其称为 `eval_label`，因此同一文件会以两个名称固定；latent 运行也就只会与其他 latent 运行比较其固定值。别名加入前的测量显示，唯一受影响的现有情况是 `us_firm_characteristics/fwd_class_1m`，四个模型家族都固定到 04c53aa6a847。因此，统一这两个名称不会拒绝当前任何可登记的运行，同时会开始比较此前未比较的值。
    """
    ordinary = _spec(model_based=SHA_A)
    ordinary["computation"]["input_data_spec"]["artifacts"]["eval_label"] = {
        "sha256": "e" * 64,
        "size": 14,
    }
    register_training_run("etfs", ordinary, case_dir=tmp_path)

    latent = _latent_spec(model_based=SHA_A, config_name="pca_eval")
    latent["computation"]["input_data_spec"]["files"].append(
        {"role": "evaluation_label", "sha256": "sha256:" + "9" * 64}
    )
    with pytest.raises(ValueError, match="eval_label"):
        register_training_run("etfs", latent, case_dir=tmp_path)
    assert _registered(tmp_path) == 1


def test_the_alias_does_not_refuse_the_vintage_the_population_holds(tmp_path: Path) -> None:
    """另一半检查，用于证明别名调整安全，而非只是收紧规则。"""
    ordinary = _spec(model_based=SHA_A)
    ordinary["computation"]["input_data_spec"]["artifacts"]["eval_label"] = {
        "sha256": "e" * 64,
        "size": 14,
    }
    register_training_run("etfs", ordinary, case_dir=tmp_path)

    latent = _latent_spec(model_based=SHA_A, config_name="pca_eval")
    latent["computation"]["input_data_spec"]["files"].append(
        {"role": "evaluation_label", "sha256": "sha256:" + "e" * 64}
    )
    register_training_run("etfs", latent, case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_a_files_list_pinning_one_role_twice_is_refused(tmp_path: Path) -> None:
    """这是规格缺陷，而非第二个制品版本，因此后续记录不能悄然覆盖。"""
    latent = _latent_spec(model_based=SHA_A)
    latent["computation"]["input_data_spec"]["files"].append(
        {"role": "financial", "sha256": "sha256:" + "7" * 64}
    )
    with pytest.raises(ValueError, match="two shas for role"):
        register_training_run("etfs", latent, case_dir=tmp_path)


def test_a_run_pinning_no_artifacts_at_all_is_not_blocked(tmp_path: Path) -> None:
    """规格不包含这三种结构时，就没有固定任何制品，也不会被拒绝。

    遇到空映射时，保护条件会提前返回，这一点必须保留：对于无法读取输入的模型家族，检查力度会较弱，但不会提出其永远无法满足的拒绝条件。虽然读取了全部三种结构后，九个现有注册表中已没有这种情况，但早期规格或未来的生产者仍可能出现。
    """
    register_training_run("etfs", _spec(model_based=SHA_A), case_dir=tmp_path)
    bare = _spec(model_based=SHA_B, config_name="bare")
    bare["computation"]["input_data_spec"] = {"schema_version": 1, "fingerprint": "none"}
    register_training_run("etfs", bare, case_dir=tmp_path)
    assert _registered(tmp_path) == 2


def test_recording_a_supersession_declares_it_in_the_registry(tmp_path: Path) -> None:
    """作者的一次操作会保留两条记录，因此拒绝消息中应指出可完成此操作的命令。

    `scripts/record_artifact_supersession.py` 会在两个文件都仍保留在磁盘上时，逐折确认新制品扩展了旧制品，而非取代旧制品。这正是允许新训练运行加入基于旧版本拟合的总体的情况，因此该脚本现在也会在此声明这一关系。
    """
    import hashlib
    import subprocess
    import sys

    import polars as pl

    from case_studies.utils.artifact_digest import write_artifact

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _frame(folds: range) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "fold": [f for f in folds for _ in range(2)],
                "symbol": [s for _ in folds for s in ("AAA", "BBB")],
                "feature": [float(f * 10 + i) for f in folds for i in range(2)],
            }
        )

    features = tmp_path / "features"
    features.mkdir()
    old = features / "superseded.parquet"
    write_artifact(
        _frame(range(3)), old, keys=["fold", "symbol"], written_by="t", fold_column="fold"
    )
    new = features / "model_based.parquet"
    write_artifact(
        _frame(range(4)), new, keys=["fold", "symbol"], written_by="t", fold_column="fold"
    )

    register_training_run("etfs", _spec(model_based=_sha(old)), case_dir=tmp_path)

    repo_root = Path(__file__).resolve().parent.parent
    done = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "record_artifact_supersession.py"),
            "--superseded",
            str(old),
            "--current",
            str(new),
        ],
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    assert done.returncode == 0, done.stderr
    assert "supersedes" in done.stdout, done.stdout

    # 此处连通调用的目的：记录器确认制品为扩展版本后，运行可直接使用该文件进行拟合，无需再执行第二条命令。
    register_training_run(
        "etfs", _spec(model_based=_sha(new), config_name="ridge_wide"), case_dir=tmp_path
    )
    assert _registered(tmp_path) == 2
