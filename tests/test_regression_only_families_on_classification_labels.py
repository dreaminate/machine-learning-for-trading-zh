"""A family whose runner refuses a class target must not be declared on a classification label.

Two families in this corpus fit regression estimators only, and both refuse rather than adapt:

* ``causal_dml`` builds both DML nuisance models as ``HistGradientBoostingRegressor``
  (``case_studies/utils/causal.py``) and has no classification branch at all.
* ``deep_learning`` refuses explicitly - ``case_studies/utils/deep_learning.py:374``, "sequence
  runner currently supports regression labels only" - inside ``resolve_model_request``, so a
  declared configuration on a class label stops at planning.

Neither refusal costs a fit, and that is why these declarations survive: nothing runs them, so
nothing complains. What they cost is the declared menu. The next reader compares what the
config declares against what the registry holds, sees members missing, and extends a notebook
to produce them - which for ``causal_dml`` means fitting a regressor to a class target and
registering the result as a canonical causal estimate, and for ``deep_learning`` means a run
that either narrows to the regression labels silently or stops at planning after the earlier
families have already been fitted. That is the causal_dml defect, generalized once the same
shape turned up in the sequence family.

``linear`` and ``gbm`` are not the target: both have real classification branches, and the
classification labels declare them on purpose.

A classification label is identified by ``labels.classification_eval_label`` in
``config/setup.yaml``, which names the continuous return each class target is derived from.
That is the corpus's own declaration of which labels are classification, so the check does not
depend on how a label happens to be named.
"""

from __future__ import annotations

import pytest
import yaml

from utils.paths import REPO_ROOT

# 路径锚定在 REPO_ROOT，而非当前工作目录；因此从其他目录运行 pytest 时，不会因收集到空列表而悄然通过。
SETUPS = sorted((REPO_ROOT / "case_studies").glob("*/config/setup.yaml"))

# 运行器拒绝类别目标的模型族，以及各自拒绝逻辑所在位置，方便读者遇到失败时自行核实，而非只能相信本文件的说明。
REGRESSION_ONLY_FAMILIES = {
    "causal_dml": "case_studies/utils/causal.py builds both DML nuisances as regressors",
    "deep_learning": "case_studies/utils/deep_learning.py:374 refuses a non-regression label",
}

# 仍声明此类模型族的 ``(case_study, label, family)`` 三元组；每项均归属另一条工作流程。
# `test_every_exemption_is_still_earned` 会断言每项豁免仍有依据，因此添加参数时
# 必须在同一变更中删除对应豁免，不能让它长期未被使用却仍留在清单里。
# 此前版本的清单就在一天内过时了。
KNOWN_UNFIXED = {
    ("crypto_perps_funding", "fwd_dir_8h", "deep_learning"),
    ("crypto_perps_funding", "fwd_dir_8h_3c", "deep_learning"),
}


def _classification_labels(setup_path) -> list[str]:
    setup = yaml.safe_load(setup_path.read_text()) or {}
    declared = (setup.get("labels") or {}).get("classification_eval_label") or {}
    return sorted(declared)


def _declares(case_study: str, label: str, family: str) -> bool:
    menu = REPO_ROOT / "case_studies" / case_study / "config" / "training" / f"{label}.yaml"
    if not menu.exists():
        return False
    return bool((yaml.safe_load(menu.read_text()) or {}).get(family))


CASES = [
    (path.parts[-3], label, family)
    for path in SETUPS
    for label in _classification_labels(path)
    for family in sorted(REGRESSION_ONLY_FAMILIES)
]


def test_the_corpus_declares_classification_labels_at_all():
    """若缺少此项，下面的参数化检查就可能在空列表上通过。"""
    assert SETUPS, "no case studies discovered"
    assert CASES, "no classification labels discovered; the setup.yaml key must have moved"


@pytest.mark.parametrize("case_study,label,family", CASES, ids=lambda v: str(v))
def test_no_regression_only_family_on_a_classification_label(
    case_study: str, label: str, family: str
):
    if (case_study, label, family) in KNOWN_UNFIXED:
        pytest.skip(f"{case_study}/{label} declares {family}: known unfixed instance")
    assert not _declares(case_study, label, family), (
        f"{case_study}/config/training/{label}.yaml declares `{family}` on a classification "
        f"label, and {REGRESSION_ONLY_FAMILIES[family]}"
    )


@pytest.mark.parametrize("case_study,label,family", sorted(KNOWN_UNFIXED), ids=lambda v: str(v))
def test_every_exemption_is_still_earned(case_study: str, label: str, family: str):
    """若配置已不再声明该模型族，却仍保留豁免，就会掩盖下一次回归。"""
    assert _declares(case_study, label, family), (
        f"{case_study}/{label} no longer declares `{family}`; remove it from KNOWN_UNFIXED so "
        "the check guards it"
    )
