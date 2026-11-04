"""回测实际采用的交易步长，必须与其身份记录的步长相同。

`labels.rebalance_step` 会与声明的交易频率共同决定哪些时点进行交易，因此必须写入参与哈希的规格。此前它只保存在 setup.yaml 中，同一配置采用不同步长的两次运行会生成相同哈希，第二次运行也会因“已登记”而跳过；注册表因此在一个未记录实际交易参数的规格下保留了第一次运行的结果。

ml4t/agent-workspace#1005。
"""

from __future__ import annotations

import copy
from datetime import datetime

import polars as pl
import pytest

# ---------------------------------------------------------------------------
# step 必须纳入由其决定的身份中（ml4t/agent-workspace#1005）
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
# 单位步长应等同于未指定步长（ml4t/agent-workspace#1028）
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
    """`step: 1` 必须保留在身份中，本测试记录了这一要求的实测依据。

    公共提交 `83141459` 将 `strategy.rebalance.step` 纳入哈希，但当时已有 21,995 个回测未包含此项。于是这些记录的哈希与下次运行计算的哈希都不同，任何已完成案例研究一旦重跑扫描，就会因 `a changed population named '<name>' must explicitly supersedes <hash>` 而停止（ml4t/agent-workspace#1028）。

    一个显而易见的修复方案是在哈希前移除 `step: 1`，就像上方会移除 `signal.direction == "long_only"` 一样：`gather_every(1)` 会原样返回日程，因此 `step: 1` 与未设置 step 时代表相同的交易决策；这样能恢复 21,995 条记录中的 16,423 条，且不会使其余记录失效。

    **这样做并不可靠，且原因必须明确记录。** 旧规格未携带 step，但其实际运行步长并非 1，而是运行时 `setup.yaml` 声明的值：`cme_futures/fwd_ret_21d` 为 3，`sp500_options` 为 5，`fx_pairs/fwd_ret_21d` 为 21。若移除显式默认值，*未来*使用 step 1 的规格就会与这些记录产生相同哈希，被注册表视为已登记，并在 step 1 请求下返回 step 3 的数值。这正是从另一角度重现 ml4t/agent-workspace#1005，而且不会发出提示。

    `cme_futures`、`crypto_perps_funding`、`fx_pairs` 和 `sp500_options` 中有 5,572 条记录处于这种有歧义的状态。可靠的修复方式是在规格中记录每条旧记录的实际执行步长并重新计算哈希——`preset_path` 已采用这一方式——但其中 5,570 条记录属于 848 个正式总体，而这些总体自身的身份就是其成员清单的哈希，因此若不重写沿袭关系，就无法完成修复。#1028 记录了最终处理方式。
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
        """任何修复方案都必须保留 #1005 所涉及的这一部分。

        修正后的步长必须改变身份，否则修正后的运行会与其要替代的记录产生相同哈希，并作为已登记运行而被跳过。
        """
        from case_studies.utils.registry.specs import backtest_hash_from_parts

        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(5)
        )
        assert backtest_hash_from_parts("pred123", _spec(3)) != backtest_hash_from_parts(
            "pred123", _spec(1)
        )


# ---------------------------------------------------------------------------
# step 只有通过 `label=` 才会写入身份（ml4t/agent-workspace#1028）
# ---------------------------------------------------------------------------


class TestAnUnlabelledSpecCannotBeBuiltWhereAStepIsDeclared:
    """调用方能够构建的规格，其哈希必须与运行登记时的身份一致。

    `build_backtest_spec` 只有在标签能解析出 step 时才会输出 `strategy.rebalance.step`；而 `run_backtest` 会将已声明的 step 加盖到收到的任意规格上。因此，同一次回测会产生两个身份：调用方提供标签时一个，不提供标签时另一个；但实际只会登记前者。

    这并非理论问题。`us_firm_characteristics/11_backtest` 构建扫描规格时没有传入标签，便预先计算哈希以决定是否跳过，之后才将规格交给 `run_backtest`；而后者会在登记前加盖 step。2026-09-07 对该案例研究注册表的测量显示：**2,276 条基准记录中的 2,276 条**所用哈希，笔记本自身的跳过检查都不会计算，因此重跑时会将每条记录都重新计算。

    #1028 提出时整个代码库中尚未包含该键的 21,117 条记录现已全部处理：每个注册表均已在 2026-09-06/07 重新扫描，全部 15,152 条现存记录都带有该键。因此，step 会继续像 `83141459` 要求的那样纳入身份。本测试修复的是重新扫描后仍然存在的问题：该键按条件输出，而该条件由参数决定。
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
