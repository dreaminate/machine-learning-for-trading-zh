"""案例研究缩减总体运行中的每个阶段都必须覆盖相同标的。

`tests/overrides.yaml` 会将 `MAX_SYMBOLS: 5` 注入 `nasdaq100_microstructure` 的第 01–05 阶段，以便在 CI 中缩小流水线运行规模。各阶段必须选取相同的五个标的；否则，标签和金融特征使用一组标的，时序特征使用另一组，只有一侧选中的标的就会连接到空值特征——结果错误却不会触发运行失败。

规则统一之前，对该夹具的测量结果为：`02_labels` 和 `03_financial_features` 通过加载器缩减到由固定种子抽取的随机样本 {AAPL, AMD, CMCSA, CSCO, SIRI}；而 `04_model_based_features` 选择了观测次数最多的五个标的 {AAPL, AMD, AMZN, FB, TSLA}。其中有三个标的完全没有时序特征。

现在只使用一套规则（`utils.data_quality.top_entities`），并由 `tests/test_data_quality.py` 在无数据条件下固定验证；第 `04`、`05` 阶段会调用该规则，而不再自行排序。直到 2026-09-05 才完成这一改动。真正暴露问题的是生产面板，而非测试夹具：整个窗口内有报价的所有标的都处在补齐后的同一分钟网格上，因此 115 个标的具有相同的行数，降序排序会返回 group-by 的内部顺序。同一缩减配置、同一代码、同一数据，对第 04 阶段运行两次，分别选择了 {AAPL, MSFT, TSLA} 和 {AMZN, FB, GOOG}。夹具未能暴露此问题，因为其前五名的边界恰好没有并列。

因此，本测试检查的是：两个笔记本都不再包含可能产生不稳定结果的自有表达式；并且各阶段注入的 overrides 数量仍保持一致。二者均不需要数据。原先基于夹具检查并列值是否跨过选取边界的测试，已随相关表达式一并删除。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
CASE_STUDY = "nasdaq100_microstructure"
REDUCED_STAGES = ("02_labels", "03_financial_features", "04_model_based_features", "05_evaluation")


def _injected_max_symbols(stage: str) -> int | None:
    overrides = yaml.safe_load((REPO_ROOT / "tests" / "overrides.yaml").read_text()) or {}
    entry = overrides.get(f"case_studies/{CASE_STUDY}/{stage}") or {}
    value = (entry.get("parameters") or {}).get("MAX_SYMBOLS")
    return int(value) if value else None


def test_the_overrides_still_reduce_these_stages() -> None:
    """为下方测试提供保护：若没有参数注入，下方断言将不起作用。"""
    injected = {stage: _injected_max_symbols(stage) for stage in REDUCED_STAGES}
    assert all(injected.values()), f"no MAX_SYMBOLS injected for {injected}"


def test_every_reduced_stage_is_given_the_same_size() -> None:
    """数量相同并不足以证明标的相同，但数量不同已足以说明总体不一致。"""
    sizes = {_injected_max_symbols(stage) for stage in REDUCED_STAGES}
    assert len(sizes) == 1, f"stages 02-05 are reduced to different sizes: {sizes}"


@pytest.mark.parametrize("stage", ("04_model_based_features", "05_evaluation"))
def test_a_reducing_stage_reaches_the_shared_rule(stage: str) -> None:
    """02 和 03 通过加载器缩减总体；04 和 05 则各自执行缩减。

    核心问题在于它们是否按*相同方式*缩减总体；答案应由实际调用的函数决定，而非由某个测试夹具恰好具有的行数决定。
    """
    source = (REPO_ROOT / "case_studies" / CASE_STUDY / f"{stage}.py").read_text()
    assert "top_entities" in source, f"{stage} does not reach utils.data_quality.top_entities"


@pytest.mark.parametrize("stage", ("04_model_based_features", "05_evaluation"))
def test_a_reducing_stage_has_no_expression_of_its_own(stage: str) -> None:
    """局部计数后取前 N 项正是导致不稳定的写法，因此本测试会拒绝这种结构。

    匹配基于解析后的源码，而非文本：只要同一表达式中任何位置出现 `group_by(...)` 后接 `head(...)`，就视为沿实体轴缩减，不论计数值如何表示。此调用链只能存在于 `top_entities` 中。
    """
    import ast

    tree = ast.parse((REPO_ROOT / "case_studies" / CASE_STUDY / f"{stage}.py").read_text())
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain, cursor = [], node
        while isinstance(cursor, ast.Call) and isinstance(cursor.func, ast.Attribute):
            chain.append(cursor.func.attr)
            cursor = cursor.func.value
        if "head" in chain and "group_by" in chain and "sort" in chain:
            offenders.append((node.lineno, ".".join(reversed(chain))))
    assert offenders == [], (
        f"{stage} reduces its entity axis with an expression of its own: {offenders}. "
        "Every reduction goes through utils.data_quality.top_entities, which breaks the "
        "row-count tie on the entity name; an untied sort returns the group-by's order and "
        "picked two different universes on two runs of the same configuration."
    )
