"""预测时效上限会改变回测结果，因此必须反映在身份中。

ml4t/agent-workspace#1135。`17_costs.py` 会通过向后 as-of join，将分钟级预测对齐到更粗粒度的 bar 上。该联接只会在标的序列开始之前产生空值，因此删除空值只会裁去前缘，不会处理其他部分：标的序列*结束*之后的每根 bar 都会在面板剩余期间继续沿用其最后一次评分。该注册表的 `fwd_dir_15m` 预测测量显示，113 个标的中有 11 个在样本中途停止，联接产生的最长匹配为 252 个交易时段，即整个面板长度。

限制预测时效会改变回测使用的数据，但不会改变 `prediction_hash` 或策略规格。因此，若不作声明，有限时效和无限时效的运行会得到相同哈希，后者就会读取前者的结果。这与 ml4t/agent-workspace#911 完全相同，只是发生在上一层：当时缩减的是价格面板，此处缩减的是对齐后的预测；两种情况下，调用方都必须在计算哈希前声明所作的缩减。

`prediction_age_declaration` 会构建声明，而 `build_backtest_spec(prediction_age=...)` 会将其放在 `strategy.signal` 中，并整体纳入哈希。如果调用方没有声明任何时效上限，就会生成与该参数存在前完全相同的规格，因此所有已登记回测的身份保持原样；前两项测试会分别验证这两个方面。
"""

from __future__ import annotations

from copy import deepcopy

import polars as pl
import pytest

from case_studies.utils.backtest_loaders import get_backtest_config
from case_studies.utils.backtest_presets import build_backtest_spec, prediction_age_declaration
from case_studies.utils.registry.specs import backtest_hash_from_parts

CASE_STUDY = "nasdaq100_microstructure"


def _prices() -> pl.DataFrame:
    timestamps = pl.datetime_range(
        pl.datetime(2020, 6, 30), pl.datetime(2020, 7, 30), "1d", eager=True
    )
    return pl.DataFrame(
        {"timestamp": timestamps, "symbol": "AAPL", "close": 100.0},
    )


def _spec(**kwargs) -> dict:
    config = get_backtest_config(CASE_STUDY)
    base = dict(
        prices=_prices(),
        prediction_hash="p" * 12,
        initial_cash=1_000_000.0,
        signal={"method": "equal_weight_top_k", "top_k": 5},
        chapter="ch18",
        label=config.primary_label,
    )
    return build_backtest_spec(CASE_STUDY, config, **deepcopy(base), **kwargs)


def _hash(spec: dict) -> str:
    return backtest_hash_from_parts("p" * 12, spec)


def _declaration(*, dropped: int = 19_667, kept: int = 283_974, symbols: int = 12) -> dict:
    return prediction_age_declaration(
        max_age_sessions=1, dropped=dropped, kept=kept, symbols_dropped=symbols
    )


def test_a_cadence_that_drops_nothing_hashes_exactly_as_it_did_before() -> None:
    """兼容性检查的另一半，以及为何仅在确实应用上限时才写入该键。"""
    without = _spec()
    explicit_none = _spec(prediction_age=None)

    assert "prediction_age" not in without["strategy"]["signal"]
    assert _hash(without) == _hash(explicit_none)


def test_a_bound_that_drops_rows_gets_an_identity_of_its_own() -> None:
    """复现缺陷。若没有此项检查，对于已经保存结果行的注册表，修复就不可见。

    `prediction_hash` 标识的是完整预测集，而非本次运行实际使用的子集；对齐数据帧上的筛选也不会改变策略规格。因此，重新运行已扫描过的频率时，会返回未经时效限制的旧结果，且没有任何信息表明这一点。
    """
    assert _hash(_spec()) != _hash(_spec(prediction_age=_declaration()))


def test_two_different_drops_are_two_identities() -> None:
    """声明中不仅要记录时效上限，还要记录筛选后的数量。

    两次运行可以声明相同的时效容差，却使用不同的数据行：它们所依据的预测集会随每次重拟合而变化；即使时效上限相同，较早移出总体的标的也会形成不同的投资组合。若声明只包含 `max_age_sessions`，就会将这些运行合并成同一身份，这正是整个键要防止的缺陷。
    """
    thirty_minute = _spec(prediction_age=_declaration(dropped=19_667, kept=283_974))
    four_hour = _spec(prediction_age=_declaration(dropped=3_593, kept=51_762))

    assert _hash(thirty_minute) != _hash(four_hour)


def test_a_bound_that_removed_nothing_cannot_be_declared() -> None:
    """若声明的上限没有筛除任何数据，就不应在实际结果未变时更改运行身份。

    拒绝此类声明可以通过规格结构本身保证上方的兼容性，而非依赖调用方记忆规则：规格中不允许表达“设置了时效上限，但未筛除任何行”。
    """
    with pytest.raises(ValueError, match="removed rows"):
        prediction_age_declaration(max_age_sessions=1, dropped=0, kept=283_974, symbols_dropped=0)


def test_the_declaration_reaches_the_hashed_block_rather_than_sitting_beside_it() -> None:
    """参数写入的位置决定了机制是否生效，因此必须明确断言，而不能假定正确。

    `strategy.signal` 会整体参与哈希。若将键写入 `_hashable_strategy_spec` 会剥除的字段中，或写在 `strategy` 以外，它看起来像作出了声明，实际却不会改变身份；这与本功能要修复的缺陷无法区分。
    """
    spec = _spec(prediction_age=_declaration())

    assert spec["strategy"]["signal"]["prediction_age"] == {
        "max_age_sessions": 1,
        "dropped": 19_667,
        "kept": 283_974,
        "symbols_dropped": 12,
    }
