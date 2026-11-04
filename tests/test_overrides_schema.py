"""``tests/overrides.yaml`` 中的条目只能包含执行框架实际读取的键。

``invocations_for`` 已会拒绝某个 invocation *内部*的未知键，但对条目本身没有此类检查，因此 ``env:`` 会被接受，却没有任何地方读取它：``test_chapter_notebook`` 调用 ``run_notebook`` 时没有传入 ``extra_env``，papermill 所能看到的参数仅来自 ``sole_invocation(...).parameters``。

该问题长期未被发现，是因为一个没有作用的缩减设置不会表现为缩减失效。``12_gradient_boosting/08_shap_analysis`` 曾将 ``MAX_SYMBOLS: 10`` 放在 ``env:`` 下，而每个单元格超时为 300 秒；实际却使用完整总体进行训练。成本表现为笔记本运行缓慢，而完整总体运行确实会比较慢，这并非真正缺陷。在 ``12_gradient_boosting/07_hpo_comparison`` 中也犯过同样错误，耗费了 900 秒的限时运行后才发现注入参数缺失。

此处采用两项检查，因为任何一项单独使用都可绕过。第一项是显式清单，能捕获现有键的拼写错误，绕过它必须显式修改清单。第二项则依据文件自身结构进行判断：无论位置如何，名称为 SCREAMING_SNAKE 的映射都属于缩减参数；因此新编造的此类键也会失败，无需有人记得更新清单。
"""

from __future__ import annotations

import pytest
import yaml

from tests.pm_helpers import KNOWN_OVERRIDE_KEYS, OVERRIDES_PATH, invocations_for

SCREAMING_SNAKE = "_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _entries(raw: dict) -> dict[str, dict]:
    return {key: value for key, value in raw.items() if isinstance(value, dict)}


def unknown_keys(raw: dict) -> dict[str, list[str]]:
    """按笔记本列出每个条目中没有读取方使用的键。"""
    found = {}
    for key, entry in _entries(raw).items():
        unknown = sorted(set(entry) - KNOWN_OVERRIDE_KEYS)
        if unknown:
            found[key] = unknown
    return found


def _looks_like_a_reduction(value: object) -> bool:
    """所有键名均为 SCREAMING_SNAKE 格式的映射，即 papermill 参数名。"""
    if not isinstance(value, dict) or not value:
        return False
    return all(
        isinstance(name, str) and name and set(name) <= set(SCREAMING_SNAKE) for name in value
    )


def reductions_papermill_never_sees(raw: dict) -> dict[str, list[str]]:
    """条目中声明、但 papermill 不会读取的参数名。"""
    found = {}
    for key, entry in _entries(raw).items():
        injected = set()
        for run in invocations_for(entry, key=key):
            injected |= set(run.parameters)
        stranded = []
        for name, value in entry.items():
            if name in ("parameters", "invocations") or not _looks_like_a_reduction(value):
                continue
            stranded += [f"{name}.{param}" for param in value if param not in injected]
        if stranded:
            found[key] = sorted(stranded)
    return found


@pytest.fixture(scope="module")
def overrides() -> dict:
    return yaml.safe_load(OVERRIDES_PATH.read_text()) or {}


def test_no_entry_carries_a_key_nothing_reads(overrides) -> None:
    found = unknown_keys(overrides)
    assert not found, (
        f"tests/overrides.yaml entries carry keys no reader looks at: {found}. "
        f"Either the key is a typo for one of {sorted(KNOWN_OVERRIDE_KEYS)}, or it is new "
        f"and needs both a reader and a line in pm_helpers.KNOWN_OVERRIDE_KEYS naming it."
    )


def test_every_declared_reduction_reaches_papermill(overrides) -> None:
    found = reductions_papermill_never_sees(overrides)
    assert not found, (
        f"tests/overrides.yaml declares parameter names papermill is never given: {found}. "
        f"A reduction written under any key but `parameters` (or an invocation's "
        f"`parameters`) leaves the notebook running at production scale."
    )


class TestTheChecksCanFail:
    """负向检查。若没有这两项，上述断言就无法被证伪。"""

    ENV_SHAPED = {"12_gradient_boosting/08_shap_analysis": {"env": {"MAX_SYMBOLS": 10}}}
    CORRECT = {"12_gradient_boosting/08_shap_analysis": {"parameters": {"MAX_SYMBOLS": 10}}}

    def test_the_key_check_rejects_the_entry_that_prompted_it(self) -> None:
        assert unknown_keys(self.ENV_SHAPED) == {"12_gradient_boosting/08_shap_analysis": ["env"]}

    def test_the_key_check_passes_a_key_the_loader_does_read(self) -> None:
        assert unknown_keys(self.CORRECT) == {}
        assert unknown_keys({"nb": {"timeout": 300, "tier": "weekly", "gpu": True}}) == {}

    def test_the_reduction_check_rejects_the_entry_that_prompted_it(self) -> None:
        assert reductions_papermill_never_sees(self.ENV_SHAPED) == {
            "12_gradient_boosting/08_shap_analysis": ["env.MAX_SYMBOLS"]
        }

    def test_the_reduction_check_passes_the_same_names_written_correctly(self) -> None:
        assert reductions_papermill_never_sees(self.CORRECT) == {}

    def test_the_reduction_check_reads_invocations_too(self) -> None:
        entry = {
            "nb": {
                "elsewhere": {"MAX_SYMBOLS": 10},
                "invocations": [{"id": "a", "parameters": {"MAX_SYMBOLS": 10}}],
            }
        }
        assert reductions_papermill_never_sees(entry) == {}

    def test_a_non_parameter_mapping_is_not_read_as_a_reduction(self) -> None:
        """`skip_reason` 一类说明文字和小写映射并非参数名。"""
        assert reductions_papermill_never_sees({"nb": {"docker_env": {"image": "benchmark"}}}) == {}
        assert unknown_keys({"nb": {"docker_env": "benchmark"}}) == {}
