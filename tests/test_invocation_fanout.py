"""tests/overrides.yaml 中的 `invocations` 必须满足的约束。

有三个案例研究将 label 作为 papermill 参数，并且声明了多个标签。在此语法建立之前，运行器只能执行一次笔记本：整条流程只运行主要标签，其他标签从未执行；但 `17_costs` 和 `20_strategy_analysis`（在 `us_firm_characteristics` 中为 `14_costs` 和 `17_strategy_analysis`）会断言每个声明的标签都有可用于排名的验证回测。五个标签中只测试一个，并不算覆盖了该断言。

并非流程中的每个阶段都将 label 作为自由参数。选择阶段之后的步骤会运行选择结果带出的那一个配置，而该配置只对应一个标签：`sp500_equity_option_analytics/17_costs` 会拒绝与其不一致的 `LABEL`；`us_firm_characteristics/14_costs` 则会用承载配置中的 label 覆盖传入值。对这些步骤执行展开会让本来只需运行一次的笔记本运行五次：第一种情况会失败四次，第二种情况会重复运行两次。因此，展开只覆盖选择之前的阶段，并在选择阶段停止。

这些检查针对声明，而非实际运行：它们确保展开覆盖案例研究声明的标签、同一流程中的各阶段采用相同展开方式、自行解析标签的阶段只运行一次，并确保 `requires_stage` 依赖关系两端的展开方式一致。只有第三项检查会打开笔记本。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from tests.pm_helpers import OVERRIDES_PATH, invocations_for

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERRIDES: dict = yaml.safe_load(OVERRIDES_PATH.read_text()) or {}

DECLARED = sorted(
    key for key, entry in OVERRIDES.items() if isinstance(entry, dict) and entry.get("invocations")
)


def _resolves_its_own_label(key: str) -> bool:
    """此笔记本是否会自行确定标签，而不是运行传入的标签？

    有两种形式可以判断，且都表示笔记本将注入值视为请求，而非最终答案。一种形式会绑定 `REQUESTED_LABEL`，将参数与实际解析出的标签分开并进行比较；另一种形式会从既非参数空默认值、也非所有阶段共用的 `bt_config.primary_label` 回退值的来源赋值给 `LABEL`。

    此约定定义在笔记本中，因此应直接从笔记本读取。若某阶段被移到选择阶段之后，正是需要本文件随之调整的变化；若将阶段清单写死在这里，就无法发现这一变化。
    """
    source = (REPO_ROOT / f"{key}.py").read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if "REQUESTED_LABEL" in names:
            return True
        if "LABEL" not in names:
            continue
        value = node.value
        if isinstance(value, ast.Constant):
            continue
        if isinstance(value, ast.Attribute) and value.attr == "primary_label":
            continue
        return True
    return False


FANNED_OUT = [key for key in DECLARED if not _resolves_its_own_label(key)]
RESOLVE_THEIR_OWN_LABEL = sorted(
    key
    for key, entry in OVERRIDES.items()
    if isinstance(entry, dict)
    and (REPO_ROOT / f"{key}.py").exists()
    and _resolves_its_own_label(key)
)


def _declared_labels(case_study: str) -> set[str]:
    """从案例研究自身的 setup.yaml 中读取其要扫描的标签。"""
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / case_study / "config" / "setup.yaml").read_text()
    )
    return set(((setup.get("backtest") or {}).get("sweep") or {}).get("top_k_grid") or {})


def _case_study(key: str) -> str:
    return key.split("/")[1]


def test_some_notebook_declares_several_invocations() -> None:
    """若没有此项，下面的检查可能空洞地通过，也不会指出这一点。"""
    assert FANNED_OUT, "no entry declares `invocations`; the checks below test nothing"


def test_some_notebook_resolves_its_own_label() -> None:
    """为检查自行解析标签的阶段只运行一次，确认相同前提。"""
    assert RESOLVE_THEIR_OWN_LABEL, (
        "no notebook resolves its own label, so `_resolves_its_own_label` recognises "
        "nothing and the check below cannot fail"
    )


@pytest.mark.parametrize("key", RESOLVE_THEIR_OWN_LABEL)
def test_a_stage_that_resolves_its_own_label_runs_once(key: str) -> None:
    """选择结果带出的一个配置只对应一个标签。

    `17_costs` 遇到不属于所选配置的 `LABEL` 就会抛出异常，因此五次调用中有四次失败；`14_costs` 会将注入的标签替换为承载配置的标签，因此三次调用中有两次会重复第一次。二者都不会触及第二个标签，而无法覆盖第二个标签的展开并不能声称拥有该覆盖范围。
    """
    runs = invocations_for(OVERRIDES[key], key=key)
    assert len(runs) == 1, (
        f"{key} resolves its own label from the selection carried forward, so it has one "
        f"run to make, but {len(runs)} are declared: {[run.id for run in runs]}"
    )
    assert "LABEL" not in runs[0].parameters, (
        f"{key} is given LABEL={runs[0].parameters['LABEL']!r}, which it will refuse or "
        f"overwrite; the selection names the label here"
    )


@pytest.mark.parametrize("key", FANNED_OUT)
def test_a_fanned_out_notebook_covers_every_label_its_case_study_declares(key: str) -> None:
    """对照 setup.yaml 检查展开的目的，而非让其与自身比较。

    若只在 `backtest.sweep.top_k_grid` 中添加标签，而未在本文件中添加，案例研究就会退回到只测试部分标签，但汇总器仍声称覆盖了所有标签；由于没有其他检查会比较这两处，这一问题会悄然发生。
    """
    ids = {run.id for run in invocations_for(OVERRIDES[key], key=key)}
    assert ids == _declared_labels(_case_study(key))


def test_every_stage_of_one_chain_fans_out_the_same_way() -> None:
    """15 会读取 14 为其标签登记的结果；若某阶段覆盖范围更小，就会中断流程。

    此检查适用于将 label 作为参数的阶段。自行从选择结果解析标签的阶段则由上方检查限定为只运行一次。
    """
    by_case_study: dict[str, dict[str, set[str]]] = {}
    for key in FANNED_OUT:
        ids = {run.id for run in invocations_for(OVERRIDES[key], key=key)}
        by_case_study.setdefault(_case_study(key), {})[key] = ids
    for case_study, stages in by_case_study.items():
        assert len(set(map(frozenset, stages.values()))) == 1, (
            f"{case_study}: stages fan out over different labels: "
            + ", ".join(f"{k} -> {sorted(v)}" for k, v in sorted(stages.items()))
        )


def test_a_required_stage_offers_every_invocation_its_dependant_declares() -> None:
    """`_STAGES_RUN_HERE` 按阶段作键，因此这一条件足以保证覆盖。

    `test_case_studies.py` 只记录阶段是否运行，不记录具体调用了哪个标签；`requires_stage` 也以相同方式读取该记录。只有当前置阶段的展开范围至少与依赖它的阶段相同，这种记录方式才准确；否则，某次运行可能因为该阶段在另一个标签上的运行已通过，就被误判为所需输入已存在。
    """
    for key, entry in OVERRIDES.items():
        if not isinstance(entry, dict) or not entry.get("requires_stage"):
            continue
        required = entry["requires_stage"]
        required = [required] if isinstance(required, str) else required
        mine = {run.id for run in invocations_for(entry, key=key)}
        if mine == {None}:
            continue
        for stage in required:
            producer_key = f"{key.rsplit('/', 1)[0]}/{stage}"
            producer = OVERRIDES.get(producer_key) or {}
            theirs = {run.id for run in invocations_for(producer, key=producer_key)}
            assert theirs == {None} or mine <= theirs, (
                f"{key} runs {sorted(mine)} but requires {producer_key}, which runs "
                f"{sorted(theirs)}; the missing runs would be reported present"
            )
