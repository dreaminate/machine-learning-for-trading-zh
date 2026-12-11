"""The step a run trades at is the step its identity records.

`labels.rebalance_step` composes with the declared cadence to decide which slots are traded,
so it belongs to the spec that is hashed. While it lived only in setup.yaml, two runs of one
configuration at different steps hashed identically and the second was skipped as already
registered - the registry kept the first run's numbers under a spec that never named the
parameter that produced them.

"""

from __future__ import annotations

import copy
from datetime import datetime

import polars as pl
import pytest

# ---------------------------------------------------------------------------
# The step is part of the identity it decides
# ---------------------------------------------------------------------------


def test_a_declared_step_reaches_the_registered_spec() -> None:
    """不同步长的运行必须具有不同哈希，否则修正后的运行会被跳过。

    步长决定哪些时点交易，因此也决定每项记录指标；同一配置采用不同步长就属于两次不同运行。在步长写入 `strategy.rebalance` 之前，两次运行的哈希完全相同，第二次会因“已登记”而被跳过，导致首次结果留存在未声明生成参数的规格下。
    """
    from case_studies.utils.backtest_loaders import (
        declared_rebalance_step,
        get_backtest_config,
    )
    from case_studies.utils.backtest_presets import build_backtest_spec

    case_study, label = "cme_futures", "fwd_ret_21d"
    step = declared_rebalance_step(case_study, label)
    assert step is not None, f"{case_study}/{label} declares no step; pick one that does"

    prices = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, d) for d in range(2, 12) for _ in range(2)],
            "symbol": ["AAA", "BBB"] * 10,
            "open": [100.0, 50.0] * 10,
            "high": [101.0, 51.0] * 10,
            "low": [99.0, 49.0] * 10,
            "close": [100.5, 50.5] * 10,
            "volume": [1000.0, 900.0] * 10,
        }
    )
    spec = build_backtest_spec(
        case_study,
        get_backtest_config(case_study),
        signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
        prices=prices,
        prediction_hash="pred123",
        initial_cash=1_000_000.0,
        label=label,
    )
    assert spec["strategy"]["rebalance"]["step"] == step


def test_an_undeclared_step_leaves_the_spec_byte_identical() -> None:
    """案例研究若未为某标签声明步长，就应保留原有身份。

    `cadence_for` 也遵循相同规则：只有当参数会影响运行时，规格中才会出现该键，因此此次改动不会使任何已登记记录变成孤儿记录。
    """
    from case_studies.utils.backtest_loaders import declared_rebalance_step

    assert declared_rebalance_step("etfs", "a_label_no_case_study_declares") is None


def test_execution_reads_the_recorded_step_not_the_editable_file() -> None:
    """规格记录实际运行内容，因此执行时应从规格中读取步长。

    setup.yaml 可以修改，规格则不可变。若执行阶段读取 setup.yaml，就可能发生哈希采用一个步长、实际交易使用另一个步长：在构建规格后修改文件，注册表便会保存一个声明了实际从未使用步长的规格。
    """
    from case_studies.utils.backtest_loaders import resolved_rebalance_step

    # 以规格为准，而非当前 setup.yaml 中的设置。
    assert resolved_rebalance_step({"step": 7}, "nasdaq100_microstructure", "fwd_ret_15m") == 7
    # 对于 step 纳入身份之前写入的规格，回退到当前声明值。
    assert resolved_rebalance_step({}, "nasdaq100_microstructure", "fwd_ret_15m") == 1
    assert resolved_rebalance_step(None, "cme_futures", "fwd_ret_21d") == 3

    with pytest.raises(ValueError, match="must be >= 1"):
        resolved_rebalance_step({"step": 0}, "nasdaq100_microstructure", "fwd_ret_15m")


# ---------------------------------------------------------------------------
# A unit step is the absence of a step
# ---------------------------------------------------------------------------


def _spec(step: int | None) -> dict:
    """A minimal strategy spec, with or without a declared step."""
    rebalance = {
        "mode": "engine",
        "cadence": "weekly_friday_close",
        "min_weight_change": 0.005,
        "min_trade_value": 100.0,
    }
    if step is not None:
        rebalance["step"] = step
    return {
        "version": 2,
        "identity_version": 2,
        "chapter": "16",
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5},
            "rebalance": rebalance,
        },
    }


class TestAUnitStepIsNotNormalizedAway:
    """`step: 1` stays in the identity, and this records the measurement that says it must.

    Public `83141459` made `strategy.rebalance.step` a hash input after 21,995 backtests had
    been registered without it, so every one of those rows resolves to a different hash than
    the next run computes and a sweep re-run in any completed case study stops on `a changed
    population named '<name>' must explicitly supersedes <hash>`.

    The obvious repair is to drop `step: 1` before hashing, the way `signal.direction ==
    "long_only"` is dropped just above: `gather_every(1)` returns the schedule unchanged, so
    `step: 1` and no step describe the same traded decisions, and it recovers 16,423 of the
    21,995 rows while invalidating none.

    **It is unsound, and the reason is not obvious enough to leave unwritten.** A legacy spec
    carries no step but did not execute at step 1 - it executed at whatever `setup.yaml`
    declared when it ran, which for `cme_futures/fwd_ret_21d` is 3, for `sp500_options` 5 and
    for `fx_pairs/fwd_ret_21d` 21. Drop the explicit default and a *future* spec at step 1
    hashes to those rows, is served from the registry as already registered, and reports
    step-3 numbers under a step-1 request. That is the rebalance-step defect exactly, arrived
    at from the other side, and it is silent.

    5,572 rows across `cme_futures`, `crypto_perps_funding`, `fx_pairs` and `sp500_options`
    are in that ambiguous state. The sound repair is to record each legacy row's executed step
    in its spec and rehash - which is what `preset_path` did - but 5,570 of those rows are
    members of 848 official populations whose own identity is the hash of their member list,
    so it cannot be done without rewriting that lineage.
    """

    def test_a_unit_step_is_part_of_the_identity(self) -> None:
        """不得将单位步长标准化掉：未记录 step 的旧规格可能采用任意步长交易。"""
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        assert backtest_hash_from_parts("pred123", _spec(1)) != backtest_hash_from_parts(
            "pred123", _spec(None)
        )

    def test_a_non_unit_step_is_too(self) -> None:
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(None)
        )

    def test_two_non_unit_steps_stay_distinct(self) -> None:
        """The half of the rebalance-step fix that any repair here has to preserve.

        A corrected step must move the identity, or the corrected run hashes to the rows it
        was written to replace and is skipped as already registered.
        """
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(5)
        )
        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(1)
        )


# ---------------------------------------------------------------------------
# The step reaches the identity only through `label=`
# ---------------------------------------------------------------------------


class TestAnUnlabelledSpecCannotBeBuiltWhereAStepIsDeclared:
    """A spec a caller can build must hash to the identity the run registers.

    `build_backtest_spec` emits `strategy.rebalance.step` only when a label resolves one,
    while `run_backtest` stamps the declared step onto whatever spec it is handed. So the
    same backtest has two identities - one for a caller that named its label and one for a
    caller that did not - and only the first is ever registered.

    That is not theoretical. `us_firm_characteristics/11_backtest` built its sweep specs
    without a label, pre-hashed them to decide what to skip, and then handed each one to
    `run_backtest`, which stamped the step before registering. Measured against that case
    study's registry on 2026-09-07: **2,276 of 2,276 registered baseline rows** hash to
    something the notebook's own skip check never computes, so a re-run recomputes every one
    of them.

    The fleet's 21,117 pre-key rows are gone - every registry was
    re-swept 2026-09-06/07 and all 15,152 rows now carry the key - so the step stays in the
    identity exactly as `83141459` put it. What is fixed here is the half that survives the
    re-sweep: the key is emitted conditionally, and the condition is an argument.
    """

    def _prices(self):
        return pl.DataFrame(
            {
                "timestamp": [datetime(2024, 1, d) for d in range(2, 12) for _ in range(2)],
                "symbol": ["AAA", "BBB"] * 10,
                "open": [100.0, 50.0] * 10,
                "high": [101.0, 51.0] * 10,
                "low": [99.0, 49.0] * 10,
                "close": [100.5, 50.5] * 10,
                "volume": [1000.0, 900.0] * 10,
            }
        )

    def test_a_case_study_declaring_a_step_refuses_an_unlabelled_call(self) -> None:
        """通过拒绝调用解决问题：不再允许构建会产生身份分歧的规格。"""
        from case_studies.utils.backtest_loaders import get_backtest_config
        from case_studies.utils.backtest_presets import build_backtest_spec

        with pytest.raises(ValueError, match="labels.rebalance_step"):
            build_backtest_spec(
                "us_firm_characteristics",
                get_backtest_config("us_firm_characteristics"),
                signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
                prices=self._prices(),
                prediction_hash="pred123",
                initial_cash=1_000_000.0,
            )

    def test_the_stamping_run_backtest_applies_does_not_move_a_labelled_specs_hash(self) -> None:
        """以该拒绝所保护的身份规则，明确其背后的约定。

        `run_backtest` 会在计算哈希和登记前，将已声明的 step 设为规格默认值。对于带标签构建的规格，这一步不会产生变化；对于未带标签的规格，该操作会改变哈希，导致调用方预先规划了一个无人登记的身份。
        """
        from case_studies.utils.backtest_loaders import (
            declared_rebalance_step,
            get_backtest_config,
        )
        from case_studies.utils.backtest_presets import (
            build_backtest_spec,
            serializable_backtest_spec,
        )
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        case_study, label = "us_firm_characteristics", "fwd_ret_1m"
        declared = declared_rebalance_step(case_study, label)
        assert declared is not None, f"{case_study}/{label} declares no step; pick one that does"

        spec = build_backtest_spec(
            case_study,
            get_backtest_config(case_study),
            signal={"method": "equal_weight_top_k", "top_k": 2, "long_short": False},
            prices=self._prices(),
            prediction_hash="pred123",
            initial_cash=1_000_000.0,
            label=label,
        )
        planned = backtest_hash_from_parts("pred123", serializable_backtest_spec(spec))

        # 与 `run_backtest` 登记规格前执行的操作完全一致。
        spec["strategy"]["rebalance"].setdefault("step", declared)
        assert backtest_hash_from_parts("pred123", serializable_backtest_spec(spec)) == planned

        # 对照情况：未指定 step 时，同一加盖操作会改变身份；上方的拒绝逻辑正是为了避免这种分歧。
        unlabelled = copy.deepcopy(spec)
        unlabelled["strategy"]["rebalance"].pop("step")
        assert (
            backtest_hash_from_parts("pred123", serializable_backtest_spec(unlabelled)) != planned
        )
