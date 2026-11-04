"""用于声明重拟合时要退役哪个总体快照的笔记本参数。

若某个名称已有总体成员列表，`OfficialPopulation.create` 就会拒绝在该名称下发布已变更的列表，除非运行明确指出要替代哪个快照——见 `case_studies/research/ population.py:246`，其中规定 `a changed population named ... must explicitly supersedes ...`。

拒绝发生得很快，因此很容易被搁置。`run_model_population` 会在拟合任何模型之前创建总体——`execution.py:584` 和 `:596` 都会先制作快照，再调用 `run_official_model_subset`——因此缺少该参数的笔记本会在几秒内失败，而非扫描完成后才失败。但它无法继续：要更改成员列表，必须先有人修改笔记本，而笔记本修改受来源门控约束，不能在交互提示中完成。

`create` 会先比较成员列表，因此重新运行时若发布的列表逐字节相同，就会返回现有总体，不受 `supersedes` 值影响。每次重复运行时，该参数都不起作用；只有在成员列表变宽或变窄时才需要它——重写代码时很容易认为此类参数多余而删除，却没意识到它承担了关键功能。

要处理这一拒绝，唯一方式是使用 papermill 可设置的参数。因此，本测试会检查必须同时成立的三个条件：参数名称存在；它位于 papermill 能够注入参数的标记单元格中；该参数最终传递到调用处。单独满足其中任意一项都不起作用。

此问题发现于 `origin/rescue/nasdaq100-07-gbm-rewrite-main`。该分支重写了 `07_gbm`，并删除了前一版本携带的参数；当时注册表中已存在两个名为 `nasdaq100_microstructure-gbm-validation-v1` 的总体。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# 调用 publish 时未传入该参数的笔记本。清单当前为空，且测试会检查其确实为空：
# `test_every_exemption_is_still_earned` 会断言每项豁免仍有必要，因此添加参数时
# 必须在同一变更中删除对应豁免，不能让它长期未被使用却仍留在清单里。
# `crypto_perps_funding/06_linear.py` 曾是唯一条目，并在同日的
# stefan-jansen/machine-learning-for-trading#721 中移除了该豁免。
KNOWN_UNDECLARED: set[str] = set()


def _publishes_a_population(source: str) -> bool:
    return any(
        isinstance(node, ast.Call) and _call_name(node) == "run_model_population"
        for node in ast.walk(ast.parse(source))
    )


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _discover() -> list[str]:
    """查找所有会发布总体的案例研究笔记本。

    通过发现逻辑扫描，而非硬编码清单：新增一个会发布总体的笔记本正是本检查要防范的情形，固定清单无法发现它。扫描范围限定于编号笔记本，因此不会将定义调用逻辑的 `case_studies/research/execution.py` 纳入。
    """
    found = []
    for path in sorted((REPO / "case_studies").glob("*/[0-9]*.py")):
        if _publishes_a_population(path.read_text()):
            found.append(str(path.relative_to(REPO)))
    return found


NOTEBOOKS = _discover()
GUARDED = [path for path in NOTEBOOKS if path not in KNOWN_UNDECLARED]


def test_the_corpus_publishes_populations_at_all():
    """若缺少此项，下面的参数化检查可能在空列表上通过。"""
    assert len(NOTEBOOKS) > 10, f"only {len(NOTEBOOKS)} publishing notebooks discovered"
    assert GUARDED


@pytest.mark.parametrize("path", GUARDED)
def test_the_parameter_is_in_the_parameters_cell(path: str):
    """Papermill 只会覆盖标记单元格中的名称；其他位置的名称都是常量。"""
    cells = (REPO / path).read_text().split("\n# %%")
    tagged = [cell for cell in cells if cell.startswith(' tags=["parameters"]')]
    assert tagged, f"{path} has no parameters cell"
    assert any("SUPERSEDES_POPULATION" in cell for cell in tagged), (
        f"{path} publishes a population without a SUPERSEDES_POPULATION parameter papermill "
        "can set, so a second run cannot answer the publish-time refusal"
    )


@pytest.mark.parametrize("path", GUARDED)
def test_the_parameter_reaches_the_publish(path: str):
    """声明参数却不将其传入调用，效果等同于未声明。"""
    tree = ast.parse((REPO / path).read_text())
    passed = [
        keyword
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _call_name(node) == "run_model_population"
        for keyword in node.keywords
        if keyword.arg == "supersedes"
    ]
    assert passed, (
        f"{path} declares SUPERSEDES_POPULATION but no run_model_population() call takes it "
        "as supersedes="
    )


@pytest.mark.parametrize("path", sorted(KNOWN_UNDECLARED))
def test_every_exemption_is_still_earned(path: str):
    """若笔记本已声明该参数，却仍保留豁免，就会掩盖下一次回归。"""
    assert path in NOTEBOOKS, f"{path} no longer publishes a population; drop the exemption"
    assert "SUPERSEDES_POPULATION" not in (REPO / path).read_text(), (
        f"{path} now declares SUPERSEDES_POPULATION; remove it from KNOWN_UNDECLARED so the "
        "check guards it"
    )
