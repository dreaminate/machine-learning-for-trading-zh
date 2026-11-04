"""防止等待重建的跳过声明永久保留。

任何跳过机制都有这样的风险：它会悄然成为常态，因为无人删除声明，导致三分之一的测试套件一直被跳过。这些测试会把问题显现出来。

如果 registry 已满足某项声明中的条件，这属于失败，而不是警告。这意味着输入已经存在，notebook 可以运行，而跳过声明正在把它隐藏起来。
"""

from __future__ import annotations

import pytest
import yaml

from tests.awaiting_rebuild import unmet_reason
from tests.pm_helpers import OVERRIDES_PATH


def _declarations() -> dict[str, dict]:
    overrides = yaml.safe_load(OVERRIDES_PATH.read_text()) or {}
    return {
        key: value["awaiting_rebuild"]
        for key, value in overrides.items()
        if isinstance(value, dict) and value.get("awaiting_rebuild")
    }


def test_every_declaration_is_well_formed():
    """必须提供 `needs.of`，并且 `needs` 必须指明可检查的对象。"""
    for key, declaration in _declarations().items():
        needs = declaration.get("needs")
        assert isinstance(needs, dict), f"{key}: awaiting_rebuild.needs must be a mapping"
        assert needs.get("of"), f"{key}: awaiting_rebuild.needs.of must name a case study"
        assert needs.keys() & {"family", "backtest_stage", "populations", "registry"}, (
            f"{key}: needs must name a family, a backtest_stage, populations, or registry"
        )
        assert declaration.get("issue"), (
            f"{key}: awaiting_rebuild.issue must name the issue tracking the missing input, "
            "so an untracked skip cannot be added"
        )


@pytest.mark.parametrize("key", sorted(_declarations()))
def test_declaration_has_not_outlived_its_reason(key):
    """声明所需的输入仍然缺失。

    重建流程生成该输入后，本测试就会失败，这正是删除该声明的信号。被跳过声明覆盖的测试随后会自行运行，无需其他修改。
    """
    reason = unmet_reason(_declarations()[key])
    assert reason is not None, (
        f"{key}: the input this skip waits for now exists in the registry. Delete the "
        f"awaiting_rebuild block from tests/overrides.yaml; the notebook's own test runs again."
    )


def test_skips_stay_a_minority():
    """限制测试套件中同时等待重建的比例。

    这不能替代上方逐项检查；真正移除声明的是该检查。此处用于捕捉声明累积速度超过重建清理速度的情况，避免等待重建的测试达到套件的三分之一。
    """
    overrides = yaml.safe_load(OVERRIDES_PATH.read_text()) or {}
    waiting = len(_declarations())
    assert waiting <= 40, (
        f"{waiting} notebooks are awaiting the rebuild out of {len(overrides)} declared. "
        "The rebuild is meant to retire these, not accumulate them."
    )
