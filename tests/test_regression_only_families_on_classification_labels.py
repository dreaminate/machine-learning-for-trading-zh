"""若模型族运行器拒绝类别目标，就不得在分类标签下声明该模型族。

此代码库中有两个模型族只拟合回归估计器，遇到分类目标都会拒绝，而不会调整模型：

* ``causal_dml`` 会将两个 DML 干扰模型都构建为 ``HistGradientBoostingRegressor``
  （``case_studies/utils/causal.py``），完全没有分类分支。
* ``deep_learning`` 会在 ``resolve_model_request`` 内明确拒绝：``case_studies/utils/deep_learning.py:374`` 中提示 "sequence runner currently supports regression labels only"，因此在分类标签下声明配置会在计划阶段停止。

这两种拒绝都不会浪费拟合计算，因此相关声明一直留存：这些配置从未运行，也就没有报错。它们造成的问题在于菜单声明不实。下一个读者会比较配置声明与注册表内容，发现缺少成员后就扩展笔记本以生成这些结果；对 ``causal_dml`` 而言，这意味着将回归器拟合到类别目标，并将结果登记为标准因果估计；对 ``deep_learning`` 而言，则可能悄然缩减到回归标签，或在前几个模型族已经完成拟合后，于计划阶段停止。这是 ml4t/agent-workspace#396 所述问题；当序列模型族也出现同样情况后，问题范围随之扩大。

``linear`` 和 ``gbm`` 不属于检查对象：二者都有实际的分类分支，且分类标签有意声明了它们。

分类标签通过 ``config/setup.yaml`` 中的 ``labels.classification_eval_label`` 字段识别，该字段会指定各类别标签所依据的连续收益。这是代码库自身对分类标签的声明，因此检查不依赖标签名称的具体写法。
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
        pytest.skip(f"{case_study}/{label} declares {family}: known unfixed instance of #396")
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
