"""对 S&P 500 options GBM 笔记本进行 notebook 层面的检查。

同目录的 `tests/test_sp500_options_linear_fold_alignment.py` 解释了为何应针对共享 research 实现测试笔记本行为，而非解析源码中的私有副本。
本文件负责检查没有共享实现可覆盖的 `07_gbm` 部分：笔记本必须遵守 notebook standard 第 T6 条规定的单元格长度上限，且其 prose 不能
断言重新执行后可能被推翻的结果。

下方列出的过期论断并非假设情形。每一条都曾出现在笔记本结论中，并在笔记本首次针对重建后的注册表执行时，被其正上方的图形直接反驳。
"""

from __future__ import annotations

from pathlib import Path

NOTEBOOK = Path("case_studies/sp500_options/07_gbm.py")

# T6 原文：“Target 15-30 lines, hard max 40.” 超过该值的单元格应在自然衔接处拆分。
MAX_CELL_LINES = 40

# 下方每条论断都被实际执行生成的图形反驳。Huber 与绝对误差并无区分——两者交错出现，且有两个 Huber 配置低于零；
# 十个配置在训练期的前五分之一内达到峰值，而非十二个。
STALE_CLAIMS = (
    "in the predicted order, and almost without overlap",
    "Every Huber configuration\n# ends on the right side of it",
    "Absolute error sits between them",
    "Twelve of the fifteen",
    "bar stands above the line at the left of the ranking",
    "the amber absolute-error lines cross back and forth near it",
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
