"""N7：每个案例研究只有两本笔记本可以撰写结果讨论，其他笔记本都不应包含。

`rules/notebook-standards.md` 的 N1 和 N7 规定了数值可以出现的位置：图形中，或标记为 `results` 的 markdown 单元格中。每个案例研究都有一本
模型分析笔记本和一本策略分析笔记本，可根据论述需要使用任意数量的带标签单元格；其他笔记本最多只能有三个，通常只需一个。

此前没有检查这项要求，因此内容逐渐偏离。2026-08-25 编写检查时，有 16 本笔记本超过上限；下方逐一列出并记录数量。此清单是逐步收紧的约束，
不是豁免：未列出的笔记本不得超过上限，已列出的笔记本也不能变得更差。移除条目表示这项欠账已还清。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# `# %%` 行上带有 `results` 标签的单元格。jupytext 会将标签列表写在 .py 的单元格标记中，因此此处读取 .py；标签本身存储在 .ipynb
# 的单元格元数据中，读者不可见，也很难用 grep 搜索。
RESULTS_CELL = re.compile(r'^# %%.*tags=\[[^\]]*"results"', re.MULTILINE)

CAP = 3

# 用于解释、比较和论证结果的位置。根据 N7 豁免。
EXEMPT_SUFFIXES = ("model_analysis", "strategy_analysis")

# 截至 2026-08-25 超过上限的笔记本及当日数量。每个条目都需要将结果讨论合并到至多三个带标签的单元格中。修复需要重新运行一次，因为任何 .py
# 改动都会使已执行的 .ipynb 过期；因此应在笔记本因其他原因下次重跑时一并修复，而非集中安排一次 sweep。
KNOWN_OVER_CAP = {
    "case_studies/cme_futures/06_linear.py": 4,
    "case_studies/cme_futures/07_gbm.py": 6,
    "case_studies/crypto_perps_funding/07_gbm.py": 6,
    # 该笔记本于 2026-08-23 编写，在测量清单时也超过上限，但当时位于未合并分支，因此 sweep 无法发现它。这与上方条目属于同一欠账，而非新偏差。
    # 四个单元格分别是 prediction catalog、决策时钟、覆盖率检查和 sweep 结果；前三项可合并为一个介绍回测对象的单元格。待该笔记本下次 canonical
    # 运行时一并修复；该运行依赖 #636，因为 crypto_perps_funding 在 196 个已迁移的 deep-learning prediction identity 完成迁移前，无法重新运行第 13 步。
    "case_studies/crypto_perps_funding/13_backtest.py": 4,
    "case_studies/etfs/06_linear.py": 4,
    "case_studies/etfs/07_gbm.py": 8,
    "case_studies/fx_pairs/06_linear.py": 4,
    "case_studies/fx_pairs/07_gbm.py": 6,
    # 随 #612 引入，时间晚于首次测量此清单。该条目属于 nasdaq100_microstructure。
    "case_studies/nasdaq100_microstructure/07_gbm.py": 4,
    "case_studies/us_equities_panel/16_backtest.py": 5,
    "case_studies/us_equities_panel/17_portfolio_management.py": 5,
    "case_studies/us_equities_panel/19_costs.py": 5,
    "case_studies/us_equities_panel/18_risk_management.py": 4,
}


def _capped_notebooks() -> list[Path]:
    return sorted(
        p for p in REPO.glob("case_studies/*/[0-9]*.py") if not p.stem.endswith(EXEMPT_SUFFIXES)
    )


def _count(path: Path) -> int:
    return len(RESULTS_CELL.findall(path.read_text(encoding="utf-8", errors="replace")))


@pytest.mark.parametrize("path", _capped_notebooks(), ids=lambda p: p.name)
def test_results_cells_within_cap(path: Path) -> None:
    rel = path.relative_to(REPO).as_posix()
    count = _count(path)
    allowed = KNOWN_OVER_CAP.get(rel, CAP)
    assert count <= allowed, (
        f"{rel} has {count} cells tagged `results`; N7 caps a notebook that is not the "
        f"case study's model-analysis or strategy-analysis at {CAP}"
        + (
            f" (recorded at {allowed} on 2026-08-25 and may not grow)"
            if rel in KNOWN_OVER_CAP
            else ""
        )
        + ". Consolidate the discussion into the model-analysis notebook, or fold the "
        "cells together. Raising the recorded count is not a fix."
    )


def test_known_over_cap_list_has_no_stale_entries() -> None:
    """笔记本回到上限以内后，应从清单中移除。

    若没有此测试，清单会不断累积过期条目，后续读者将无法判断哪些条目仍待处理、哪些笔记本已经修复。
    """
    fixed = {
        rel: _count(REPO / rel)
        for rel, recorded in KNOWN_OVER_CAP.items()
        if (REPO / rel).exists() and _count(REPO / rel) <= CAP
    }
    assert not fixed, (
        "these are back within the cap and their entries in KNOWN_OVER_CAP should be "
        f"deleted: {fixed}"
    )


def test_known_over_cap_list_names_real_files() -> None:
    missing = [rel for rel in KNOWN_OVER_CAP if not (REPO / rel).exists()]
    assert not missing, f"KNOWN_OVER_CAP names files that do not exist: {missing}"
