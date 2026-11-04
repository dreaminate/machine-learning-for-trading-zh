"""曾以源文件哈希标识的模型家族，改用语义实现版本。"""

# ruff: noqa: E402  # pytest.importorskip must run before the torch-backed imports

from __future__ import annotations

from copy import deepcopy

import pytest

pytest.importorskip("torch")

from case_studies.utils import causal, deep_learning, tabular_dl
from case_studies.utils.latent_factors import adapter as latent_adapter
from case_studies.utils.registry import training_hash_from_spec

PINNED_SEQUENCE_RUNNER = 1
# 自 #767（174154ad）起为 2：修正序列路径填补缺失特征的位置。自 #1090 起为 3：序列窗口按面板预期时段排列，而非按单个标的自身行顺序排列；缺失时段会保留对应单元格，并由两个已声明特征描述；样本资格条件也从未声明的零容差改为两个经过测量的边界。窗口内容和窗口集合都发生了变化。固定值会随版本有意更新：这样做是为了让版本提升成为需要记录的决定，而非阻止版本提升。
PINNED_SEQUENCE_PREPARATION = 3
PINNED_SEQUENCE_STATE = 1
# 两项版本都自 TabM 集成模型修正后提升至 2：旧实现会在 `forward` 中平均各成员输出头；这相当于线性映射的线性映射，因此 k 个成员折叠成一个有效输出头，拟合过程无法区分各个成员。忠实实现则在每个线性层加入各成员自己的秩一适配器，并优化 k 个成员损失的均值，因此每次 TabM 拟合都属于不同计算，状态布局也随之改变。旧折叠实现下的拟合无法迁移，必须重新运行。
PINNED_TABM_RUNNER = 2
PINNED_TABM_STATE = 2
PINNED_LATENT_ADAPTER = 1
# 2026-09-10 从 1 升至 2：区块置换反证检验改为比较 HAC t 统计量，而非原始效应（ml4t/agent-workspace#1120）。置换处理变量会使其脱离控制变量，因此 var(T_res) 增大，所有安慰剂效应在算术上都会向零收缩——置换分布比其代表的零假设分布更窄，且偏差方向单一，朝向“Passes”。refutation_p 是登记值，因此此项变化必须反映在身份中；因果运行没有迁移路径，须重新拟合。
PINNED_CAUSAL_RUNNER = 2


def _training_spec(source_identity: dict) -> dict:
    return {
        "identity_version": 3,
        "resolved_spec_schema": "ml4t.resolved-spec/v1",
        "execution_tier": "canonical",
        "family": "fixture",
        "label": "target",
        "seed": 42,
        "computation": {"source_identity": source_identity},
        "provenance": {},
    }


def test_sequence_identity_is_declared_and_architecture_scoped() -> None:
    assert deep_learning.SEQUENCE_RUNNER_VERSION == PINNED_SEQUENCE_RUNNER
    assert deep_learning.SEQUENCE_PREPARATION_VERSION == PINNED_SEQUENCE_PREPARATION
    assert deep_learning.SEQUENCE_STATE_VERSION == PINNED_SEQUENCE_STATE

    nlinear = deep_learning._sequence_source_identity(
        {"library": "pytorch", "params": {"architecture": "nlinear"}}
    )
    lstm = deep_learning._sequence_source_identity(
        {"library": "pytorch", "params": {"architecture": "lstm"}}
    )
    darts = deep_learning._sequence_source_identity(
        {"library": "darts", "params": {"architecture": "tsmixer"}}
    )

    # 使用字面量，而非上方的固定变量：重复本身就是保护措施。版本提升必须在两处同时记录，因此不能借由其中一处的无关修改顺带完成。
    assert nlinear == {
        "sequence_runner": 1,
        "sequence_preparation": 3,
        "sequence_state": 1,
        "backend": "pytorch/v1",
        "architecture": "nlinear/v1",
    }
    assert nlinear != lstm
    assert nlinear != darts


def test_sequence_identity_rejects_an_unversioned_architecture() -> None:
    with pytest.raises(ValueError, match="implementation version"):
        deep_learning._sequence_source_identity(
            {"library": "pytorch", "params": {"architecture": "unknown"}}
        )


def test_tabm_identity_is_declared() -> None:
    assert tabular_dl.TABM_RUNNER_VERSION == PINNED_TABM_RUNNER
    assert tabular_dl.TABM_STATE_VERSION == PINNED_TABM_STATE
    assert tabular_dl._tabm_source_identity() == {
        "tabm_runner": 2,
        "tabm_state": 2,
    }


# `sae` 版本为 2，而非 1：`run_sae_fold_with_library` 此前遗漏了 `batch_size`，库将缺省值视为整个面板组成的单个批次，因此修复前的拟合结果属于不同计算。声明的版本位于 `case_studies/utils/latent_factors/versions.py` 中，已解析路径和旧版登记路径都会读取该文件；本固定值核验的正是它们所声明的版本。
PINNED_LATENT_MODELS = {"pca": 1, "ipca": 1, "cae": 1, "sae": 2, "sdf": 1}


@pytest.mark.parametrize("model", ["pca", "ipca", "cae", "sae", "sdf"])
def test_latent_identity_is_declared_and_model_scoped(model: str) -> None:
    assert latent_adapter.LATENT_ADAPTER_VERSION == PINNED_LATENT_ADAPTER
    version = PINNED_LATENT_MODELS[model]
    assert latent_adapter._source_identity(model) == {
        "latent_adapter": 1,
        "latent_model": f"{model}/v{version}",
    }


def test_causal_identity_is_declared() -> None:
    assert causal.CAUSAL_RUNNER_VERSION == PINNED_CAUSAL_RUNNER
    assert causal._causal_source_identity() == {"causal_runner": 2}


@pytest.mark.parametrize(
    "identity",
    [
        lambda: deep_learning._sequence_source_identity(
            {"library": "pytorch", "params": {"architecture": "nlinear"}}
        ),
        tabular_dl._tabm_source_identity,
        lambda: latent_adapter._source_identity("pca"),
        causal._causal_source_identity,
    ],
)
def test_a_declared_version_change_moves_the_training_hash(identity) -> None:
    original = identity()
    changed = deepcopy(original)
    first = next(iter(changed))
    changed[first] = int(changed[first]) + 1

    assert training_hash_from_spec(_training_spec(original)) != training_hash_from_spec(
        _training_spec(changed)
    )


def test_active_source_identities_contain_no_file_digests() -> None:
    identities = [
        deep_learning._sequence_source_identity(
            {"library": "pytorch", "params": {"architecture": "nlinear"}}
        ),
        tabular_dl._tabm_source_identity(),
        latent_adapter._source_identity("pca"),
        causal._causal_source_identity(),
    ]
    assert not any(
        isinstance(value, str) and len(value) == 64
        for identity in identities
        for value in identity.values()
    )
