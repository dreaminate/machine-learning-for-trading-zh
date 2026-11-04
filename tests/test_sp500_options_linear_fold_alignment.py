"""对 S&P 500 options linear 笔记本进行 notebook 层面的检查。

此文件过去会解析笔记本源码，提取 17 个私有辅助函数并逐一测试：fold 对齐、holdout 封存、prediction-key 约定、IC 不确定性、缓存校验及
workspace 隔离。这些辅助函数是笔记本内部的副本。`06_linear` 现在使用共享 research API，副本已移除，测试也改为针对实际运行的实现：

    workspace isolation, symlink and regeneration rules  tests/test_research_workspace.py
    fold geometry, ordering, embargo, holdout sealing    tests/test_cv_splits.py
    temporal fold validation and warmup allowance        tests/test_cv_splits.py
    fold preparation and streaming                       tests/test_folds.py
    cached results and checkpoint assembly               tests/test_cv_cached_results.py
    training and prediction identity                     tests/test_fold_resolution.py
    IC, AUC and their uncertainty                        tests/test_registry_metrics.py

若只测试笔记本中的私有规则副本，共享实现损坏时测试不会失败；因此这些测试不在此重复。

剩下的是针对笔记本这一制品本身、没有共享实现可以覆盖的部分：它必须遵守 notebook standard 第 T6 条的单元格长度限制，且 prose 中不能包含
可被重跑结果推翻的结论性陈述。
"""

from __future__ import annotations

from pathlib import Path

NOTEBOOK = Path("case_studies/sp500_options/06_linear.py")

# T6 原文：“Target 15-30 lines, hard max 40.”超出该值的单元格应在自然衔接处拆分。
MAX_CELL_LINES = 40

# 这些 prose 断言了结果，而非方法。本案例研究中的数值每次重跑都会变化，因此一旦重新执行，点名具体数值的句子就会过时。
STALE_CLAIMS = (
    "linear signal here is faint",
    "best config barely clears zero",
    "declines monotonically",
    "aggressive L1 selection is worst",
)


def _code_cells() -> list[tuple[int, int]]:
    """返回配对脚本中每个代码单元格的 (1-based 起始行号, 正文行数)。"""
    lines = NOTEBOOK.read_text().splitlines()
    markers = [index for index, line in enumerate(lines) if line.startswith("# %%")]
    markers.append(len(lines))
    return [
        (start + 1, end - start - 1)
        for start, end in zip(markers, markers[1:], strict=False)
        if "[markdown]" not in lines[start]
    ]


def test_no_code_cell_exceeds_the_standards_hard_maximum() -> None:
    oversized = [(line, count) for line, count in _code_cells() if count > MAX_CELL_LINES]
    assert oversized == [], (
        f"cells over {MAX_CELL_LINES} lines at (line, length): {oversized}. "
        "Split at a load/transform/compute/visualize seam with a markdown transition."
    )


def test_prose_states_method_rather_than_a_result_a_rerun_would_falsify() -> None:
    source = NOTEBOOK.read_text()
    present = [claim for claim in STALE_CLAIMS if claim in source]
    assert present == [], f"prose asserts an outcome that a re-run can falsify: {present}"
