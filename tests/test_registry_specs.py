"""测试 case_studies/utils/registry/specs.py。

哈希确定性直接影响注册表正确性：注册表是内容寻址存储，因此任何哈希计算上的变化
（键排序、分隔符选择、seed 处理）都会悄然造成运行重复并破坏沿袭关系。

这些测试固定逐字节的精确哈希输出，确保格式调整不会改变 canonical_json 或
compute_hash，从而避免现有运行的地址发生变化。
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from case_studies.utils.registry import registration
from case_studies.utils.registry.specs import (
    _DEFAULT_ELIDED_CONFIG_KEYS,
    DEFAULT_SEED,
    HASH_LENGTH,
    _is_engine_default,
    _validate_spec,
    backtest_hash_from_parts,
    build_training_spec,
    canonical_json,
    compute_hash,
    prediction_hash_from_parts,
    training_hash_from_spec,
)

# -----------------------------------------------------------------------------
# canonical_json — 确定性序列化
# -----------------------------------------------------------------------------


def test_canonical_json_sorts_keys() -> None:
    a = canonical_json({"b": 2, "a": 1})
    b = canonical_json({"a": 1, "b": 2})
    assert a == b
    assert a == '{"a":1,"b":2}'


def test_canonical_json_uses_compact_separators() -> None:
    assert canonical_json({"x": 1}) == '{"x":1}'


def test_canonical_json_stringifies_unserializable_via_default() -> None:
    """Path、Enum、datetime 等字段会交由 `default=str` 处理，因此 spec
    序列化不会失败。"""
    from pathlib import Path

    out = canonical_json({"path": Path("/tmp/x.parquet")})
    assert "/tmp/x.parquet" in out


def test_canonical_json_is_deterministic_across_nested_structures() -> None:
    spec = {
        "outer": {"b": [3, 2, 1], "a": {"z": 9, "y": 8}},
        "flat": 42,
    }
    first = canonical_json(spec)
    second = canonical_json(spec)
    assert first == second
    # 每一层的键都会排序
    assert first.index('"a":') < first.index('"b":')
    assert first.index('"y":') < first.index('"z":')


# -----------------------------------------------------------------------------
# compute_hash — sha256 截断不变量
# -----------------------------------------------------------------------------


def test_compute_hash_default_length_is_12() -> None:
    h = compute_hash("anything")
    assert len(h) == HASH_LENGTH == 12


def test_compute_hash_is_prefix_of_full_sha256() -> None:
    content = "some_training_content"
    expected_prefix = hashlib.sha256(content.encode()).hexdigest()[:12]
    assert compute_hash(content) == expected_prefix


def test_compute_hash_length_override_respects_arg() -> None:
    assert len(compute_hash("x", length=6)) == 6
    assert len(compute_hash("x", length=64)) == 64


# -----------------------------------------------------------------------------
# training_hash_from_spec
# -----------------------------------------------------------------------------


def _base_spec(**overrides) -> dict:
    spec = {
        "family": "linear",
        "label": "fwd_ret_21d",
        "seed": 42,
        "n_folds": 5,
    }
    spec.update(overrides)
    return spec


def test_training_hash_is_deterministic() -> None:
    spec = _base_spec()
    assert training_hash_from_spec(spec) == training_hash_from_spec(dict(spec))


def test_training_hash_differs_when_seed_changes() -> None:
    assert training_hash_from_spec(_base_spec(seed=1)) != training_hash_from_spec(
        _base_spec(seed=2)
    )


def test_training_hash_differs_when_family_changes() -> None:
    assert training_hash_from_spec(_base_spec(family="gbm")) != training_hash_from_spec(
        _base_spec(family="linear")
    )


def test_training_hash_differs_when_label_changes() -> None:
    assert training_hash_from_spec(_base_spec(label="fwd_ret_5d")) != training_hash_from_spec(
        _base_spec(label="fwd_ret_21d")
    )


def test_training_hash_invariant_under_key_order() -> None:
    """调用方可以按任意顺序构造 spec 字典；哈希必须保持稳定。"""
    spec_a = {"family": "gbm", "label": "fwd_ret_21d", "seed": 42}
    spec_b = {"seed": 42, "label": "fwd_ret_21d", "family": "gbm"}
    assert training_hash_from_spec(spec_a) == training_hash_from_spec(spec_b)


# -----------------------------------------------------------------------------
# spec 校验
# -----------------------------------------------------------------------------


def test_validate_spec_missing_seed_injects_default(caplog) -> None:
    """仅缺少 seed 时：发出警告并注入 DEFAULT_SEED。"""
    with caplog.at_level("WARNING"):
        enriched = _validate_spec({"family": "gbm", "label": "fwd_ret_5d"})

    assert enriched["seed"] == DEFAULT_SEED
    assert "missing 'seed'" in caplog.text


def test_validate_spec_missing_multiple_fields_raises() -> None:
    """除缺少 seed 外，其他缺失字段都会导致硬错误。"""
    with pytest.raises(ValueError, match="missing required fields"):
        _validate_spec({"family": "gbm"})  # 缺少 label 和 seed


def test_validate_spec_does_not_mutate_original() -> None:
    original = {"family": "gbm", "label": "x"}
    enriched = _validate_spec(original)
    assert "seed" not in original  # 原对象未被修改
    assert enriched["seed"] == DEFAULT_SEED


# -----------------------------------------------------------------------------
# prediction_hash_from_parts
# -----------------------------------------------------------------------------


def test_prediction_hash_combines_training_hash_checkpoint_split() -> None:
    h = prediction_hash_from_parts("abc123", 100, "val")
    # 重建精确内容，并与公开 API 比较
    assert h == compute_hash("abc123|100|val")


def test_prediction_hash_none_checkpoint_becomes_final() -> None:
    h_none = prediction_hash_from_parts("abc", None, "val")
    h_final_str = prediction_hash_from_parts("abc", None, "val")  # 相同调用
    assert h_none == compute_hash("abc|final|val")
    assert h_none == h_final_str


def test_prediction_hash_distinct_on_split() -> None:
    assert prediction_hash_from_parts("abc", 1, "val") != prediction_hash_from_parts(
        "abc", 1, "test"
    )


def test_prediction_hash_distinct_on_checkpoint() -> None:
    assert prediction_hash_from_parts("abc", 10, "val") != prediction_hash_from_parts(
        "abc", 20, "val"
    )


# -----------------------------------------------------------------------------
# backtest_hash_from_parts
# -----------------------------------------------------------------------------


def test_backtest_hash_combines_prediction_hash_and_strategy_spec() -> None:
    strategy = {"signal": {"method": "equal_weight_top_k", "top_k": 10}}
    h = backtest_hash_from_parts("pred123", strategy)
    assert h == compute_hash(f"pred123|{canonical_json(strategy)}")


def test_backtest_hash_sensitive_to_strategy_change() -> None:
    base = {"top_k": 10}
    variant = {"top_k": 20}
    assert backtest_hash_from_parts("p1", base) != backtest_hash_from_parts("p1", variant)


def test_backtest_hash_invariant_under_strategy_key_order() -> None:
    a = {"signal": {"method": "x", "top_k": 10}, "allocation": {"method": "eq"}}
    b = {"allocation": {"method": "eq"}, "signal": {"top_k": 10, "method": "x"}}
    assert backtest_hash_from_parts("p", a) == backtest_hash_from_parts("p", b)


def test_backtest_hash_excludes_runtime_config_object() -> None:
    planned = {
        "version": 2,
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 10}},
        "backtest_config": {"cash": {"initial": 100_000.0}},
    }
    runtime = {**planned, "_runtime_backtest_config": object()}

    assert backtest_hash_from_parts("pred", runtime) == backtest_hash_from_parts("pred", planned)


def test_backtest_hash_normalizes_default_long_only_direction() -> None:
    implicit = {"strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 5}}}
    explicit = {
        "strategy": {
            "signal": {
                "method": "equal_weight_top_k",
                "top_k": 5,
                "direction": "long_only",
            }
        }
    }
    short = {
        "strategy": {
            "signal": {
                "method": "equal_weight_top_k",
                "top_k": 5,
                "direction": "short_only",
            }
        }
    }
    assert backtest_hash_from_parts("p", implicit) == backtest_hash_from_parts("p", explicit)
    assert backtest_hash_from_parts("p", implicit) != backtest_hash_from_parts("p", short)


# -----------------------------------------------------------------------------
# A config key written at its engine default is the absence of the key
# -----------------------------------------------------------------------------

_CORPUS_SPEC = Path(__file__).parent / "data" / "backtest_spec_post_0_1_6.json"

# 此 spec 所属的记录，以及引擎序列化器开始写入这三个键之前，同一配置使用的哈希。
# 两侧都已登记在 sp500_equity_option_analytics 中，六项制品的 sha256 均相同；
# 其他唯一差异是 `metadata.preset_path`，而 _HASH_EXCLUDED_METADATA 会将其剔除。
_CORPUS_PREDICTION_HASH = "8fff36062ce7"
_CORPUS_HASH_BEFORE_SERIALIZER_CHANGE = "c8212eda3bca"
_CORPUS_HASH_AS_REGISTERED_AFTER = "a25e075fd6c1"


def _corpus_spec() -> dict:
    return json.loads(_CORPUS_SPEC.read_text())


def _without_elided_keys(spec: dict) -> dict:
    """与 0.1.6 之前序列化器写入的 spec 相同：这些键直接省略。"""
    stripped = copy.deepcopy(spec)
    for (section, key), _default in _DEFAULT_ELIDED_CONFIG_KEYS:
        stripped["backtest_config"][section].pop(key, None)
    return stripped


class TestAConfigKeyAtItsEngineDefaultDoesNotReKeyTheCorpus:
    """ml4t-backtest 0.1.6 开始写入三个默认值，导致整个数据集重新生成键。

    `to_dict` 会无条件输出 `account.lock_notional_update_mode`、`feed.vwap_col` 和
    `position_sizing.share_rounding` 会无条件写入各自的数据类默认值，而 `from_dict` 会
    用相同默认值读回，因此省略这些键的 spec 与携带默认值的 spec 会构造出相同的引擎配置。
    三个键都会参与哈希，所以对已登记案例研究再次运行 sweep 时，会为注册表已有的工作写入
    第二个 `backtest_hash`：`sp500_equity_option_analytics` 中出现了 2,491 组重复记录，
    两侧六项制品的 sha256 均相同。

    该夹具来自真实的已登记 spec，因此下方第一项测试用于回归保护：任何改变已登记地址的改动
    都会使它失败。
    """

    def test_a_post_change_spec_hashes_to_the_address_it_already_has(self) -> None:
        assert (
            backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, _corpus_spec())
            == _CORPUS_HASH_BEFORE_SERIALIZER_CHANGE
        )

    def test_the_two_spellings_are_one_identity(self) -> None:
        spec = _corpus_spec()
        assert backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, spec) == backtest_hash_from_parts(
            _CORPUS_PREDICTION_HASH, _without_elided_keys(spec)
        )

    @pytest.mark.parametrize(
        ("section", "key", "value"),
        [
            ("account", "lock_notional_update_mode", "portfolio"),
            ("feed", "vwap_col", "vwap"),
            ("position_sizing", "share_rounding", "floor"),
        ],
    )
    def test_a_non_default_value_keeps_its_own_identity(
        self, section: str, key: str, value: str
    ) -> None:
        """没有这一半检查，就无法区分默认值省略与直接删掉该键。"""
        changed = _corpus_spec()
        changed["backtest_config"][section][key] = value

        assert (section, key) in {path for path, _ in _DEFAULT_ELIDED_CONFIG_KEYS}
        assert (
            backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, changed)
            != _CORPUS_HASH_BEFORE_SERIALIZER_CHANGE
        )
        assert backtest_hash_from_parts(
            _CORPUS_PREDICTION_HASH, changed
        ) != backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, _without_elided_keys(changed))

    def test_an_unlisted_key_is_hashed_even_at_its_default(self) -> None:
        """这是一份明确枚举的规则，不是“删除所有取值为默认值的键”。

        2026-09-18 对九个 canonical 注册表中的全部 27,152 个已登记回测进行测量：省略每个
        等于引擎默认值的键后，**一个**都无法复现，因为已存储的 spec 都是完整序列化结果，
        且大多数键本来就取默认值。将这种规范化泛化会导致整个数据集重新生成键。
        """
        spec = _corpus_spec()
        assert spec["backtest_config"]["account"]["allow_leverage"] is False
        without = copy.deepcopy(spec)
        without["backtest_config"]["account"].pop("allow_leverage")

        assert backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, spec) != backtest_hash_from_parts(
            _CORPUS_PREDICTION_HASH, without
        )

    def test_the_registered_post_change_address_is_not_recomputable(self) -> None:
        """The rows written under the new spelling no longer recompute - by design.

        Restoring the pre-change identity is what stops the next sweep from doubling a
        registry again, and the price is that 11,036 rows across seven registries carry a
        hash nothing recomputes. 4,410 of them have a twin under the restored identity;
        the rest need a registry-side remap.
        """
        assert (
            backtest_hash_from_parts(_CORPUS_PREDICTION_HASH, _corpus_spec())
            != _CORPUS_HASH_AS_REGISTERED_AFTER
        )


class TestTheElidedDefaultsAreTheEnginesOwn:
    def test_each_recorded_default_is_what_the_engine_writes(self) -> None:
        """引擎默认值发生变化时，此处必须失败，不能静默合并两种配置。

        这些值保存在本仓库，而不是哈希时从引擎读取，因此已登记运行的地址只取决于 spec 和
        此源文件。如果 ml4t-backtest 更改了其中某个默认值，旧 spec 中缺失的键就不再代表此值，
        必须重新审视对应条目，而不能继续沿用。
        """
        from ml4t.backtest.config import BacktestConfig

        written = BacktestConfig().to_dict()
        for (section, key), default in _DEFAULT_ELIDED_CONFIG_KEYS:
            assert written[section][key] == default, f"{section}.{key} moved in ml4t-backtest"

    @pytest.mark.parametrize(
        ("value", "default", "expected"),
        [
            (None, None, True),
            ("x", None, False),
            (False, False, True),
            (0, False, False),
            (1, True, False),
            ("nearest", "nearest", True),
            ("floor", "nearest", False),
            (1, 1.0, False),
        ],
    )
    def test_default_comparison_does_not_coerce(self, value, default, expected: bool) -> None:
        """在 Python 中 `False == 0`，因此携带 0 的 spec 不能被识别为默认值 False。"""
        assert _is_engine_default(value, default) is expected


# -----------------------------------------------------------------------------
# 回归固定值 — canonical spec 的精确哈希
# -----------------------------------------------------------------------------


def test_training_hash_regression_pin_for_canonical_spec() -> None:
    """固定最小有效 spec 的精确哈希。更改此值会使所有现有注册表条目失效，因此任何更改
    都应作为显式迁移处理，而非意外的重构。"""
    spec = {"family": "linear", "label": "fwd_ret_21d", "seed": 42}
    content = json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)
    expected = hashlib.sha256(content.encode()).hexdigest()[:12]

    assert training_hash_from_spec(spec) == expected


def test_legacy_input_lineage_remains_part_of_certified_registry_identity() -> None:
    lineage = {"fingerprint": "certified", "artifacts": {"features": {"sha256": "abc"}}}
    spec = build_training_spec(
        "linear",
        "ols",
        "fwd_ret_5d",
        n_folds=2,
        input_lineage=lineage,
    )

    assert spec["input_lineage"] == lineage
    assert training_hash_from_spec(spec) != training_hash_from_spec(
        build_training_spec("linear", "ols", "fwd_ret_5d", n_folds=2)
    )


def test_pca_preset_preserves_shipped_registry_identity() -> None:
    spec = build_training_spec(
        "latent_factors",
        "pca",
        "fwd_ret_5d",
        n_folds=5,
        n_epochs=50,
    )

    assert spec["library"] == "sklearn"
    assert spec["params"] == {"n_factors": 5}
    assert training_hash_from_spec(spec) == "c59b8988c8c7"


def test_epoch_registration_merges_spec_extra_params_on_preset_path(monkeypatch) -> None:
    captured = {}

    def capture_training_run(case_study, *, spec, **kwargs):
        captured["case_study"] = case_study
        captured["spec"] = spec
        return training_hash_from_spec(spec)

    monkeypatch.setattr(registration, "register_training_run", capture_training_run)
    monkeypatch.setattr(registration, "register_prediction_set", lambda *args, **kwargs: "pred")

    result = registration.register_epoch_checkpoint(
        "etfs",
        family="tabular_dl",
        library="tabm",
        config_name="tabm_s",
        label="fwd_ret_21d",
        n_folds=8,
        n_epochs=100,
        best_epoch=50,
        ic_mean=0.01,
        predictions=None,
        spec_extra_params={
            "batch_size": 4096,
            "input_data_spec": {"input_digest": "sha256:input"},
        },
    )

    assert captured["case_study"] == "etfs"
    assert captured["spec"]["params"]["batch_size"] == 4096
    assert captured["spec"]["params"]["input_data_spec"]["input_digest"] == "sha256:input"
    assert result == training_hash_from_spec(captured["spec"])
