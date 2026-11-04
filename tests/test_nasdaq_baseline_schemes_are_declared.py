"""`signal_passes.baseline_schemes` 必须列出声明网格所生成的方案。

合并 #1050 后，`cs-nasdaq100_microstructure` 检查失败。`14_backtest` 抛出以下错误：

    backtest.sweep.signal_passes.baseline_schemes names ['ew_top10', 'ew_top20'], which
    get_entry_schemes_for does not produce for fwd_ret_15m

随后 15、16、17 阶段因缺少 14 阶段从未登记的结果行而失败。配置本身是正确的。`get_entry_schemes_for` 会移除横截面无法实现的所有集中度方案；多空选择需要 2k 个不同标的。夹具交易 12 个标的，因此其中可以实现 `ew_top5`，而 `ew_top10` 和 `ew_top20` 都不可实现。以 n_assets=12、long_short=True 调用该函数，能够准确复现该运行中的方案列表。方案名称缺失是窄横截面下的预期结果。笔记本检查的是 `MAX_ENTRY_SCHEMES`，这是另一种缩减参数，而夹具没有设置该参数，因此它报告了一个并不存在的拼写错误。

笔记本现在会调用 `get_entry_schemes_for`，在去除可行性筛选后查询网格所声明的方案，并据此比较名称。本测试分别固定验证这两个方面：名称必须已声明；窄横截面仍须移除无法实现的方案。若没有第二项断言，即使函数完全停止筛选，第一项也仍会通过。
"""

from __future__ import annotations

import pytest

from case_studies.utils.sweep_config import get_entry_schemes_for, load_sweep

CASE_STUDY = "nasdaq100_microstructure"

# `14_backtest` 查询网格声明内容时传入的参数，而非面板能够交易的范围。该值必须不小于 setup.yaml 中任一网格声明的集中度。
NO_FEASIBILITY_LIMIT = 1_000_000


def _labels() -> list[str]:
    return sorted(load_sweep(CASE_STUDY).get("top_k_grid") or {})


def _declared_names(label: str, long_short: bool) -> set[str]:
    return {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY,
            label,
            NO_FEASIBILITY_LIMIT,
            long_short=long_short,
            ranked_width=NO_FEASIBILITY_LIMIT,
        )
    }


@pytest.mark.parametrize("label", _labels())
@pytest.mark.parametrize("long_short", [False, True])
def test_baseline_and_reference_schemes_are_names_the_grids_produce(
    label: str, long_short: bool
) -> None:
    passes = load_sweep(CASE_STUDY).get("signal_passes") or {}
    if not passes:
        pytest.skip(f"{CASE_STUDY} declares no backtest.sweep.signal_passes")

    declared = _declared_names(label, long_short)
    for key in ("baseline_schemes", "reference_schemes"):
        named = [str(n) for n in (passes.get(key) or [])]
        assert named, f"signal_passes.{key} is empty, so that pass would sweep nothing"
        missing = [n for n in named if n not in declared]
        assert not missing, (
            f"signal_passes.{key} names {missing} for {label}, which the declared "
            f"top_k/percentile/quantile grids do not produce at any cross-section width. "
            f"Names they do produce: {sorted(declared)[:8]}"
        )


def test_a_narrow_cross_section_still_drops_concentrations() -> None:
    """对照检查。若可行性筛选停止生效，上方测试就无法失败。"""
    label = _labels()[0]
    declared_k = sorted(int(k) for k in load_sweep(CASE_STUDY)["top_k_grid"][label])
    assert len(declared_k) > 1, "needs at least two concentrations to have one to drop"

    # 宽度足以实现最小集中度，但小于最大集中度。
    width = declared_k[-1]
    narrow = {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY, label, width, long_short=False, ranked_width=width
        )
    }
    assert f"ew_top{declared_k[0]}" in narrow
    assert f"ew_top{declared_k[-1]}" not in narrow


def test_the_ci_fixture_width_is_what_made_the_job_red() -> None:
    """以当时导致失败的横截面宽度重放该运行。

    本测试固定的是运行机制，而非单次事件：12 个标的的多空交易能实现最小的已声明集中度，却无法实现另外两种方案。若夹具变宽，本测试会指出这一变化；无论如何，笔记本都能继续正常运行。
    """
    fixture_n_assets = 12  # tests/overrides.yaml 中的 nasdaq100_microstructure/14_backtest
    label = "fwd_ret_15m"
    at_fixture_width = {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY,
            label,
            fixture_n_assets,
            long_short=True,
            ranked_width=fixture_n_assets,
        )
    }
    declared = _declared_names(label, long_short=True)

    assert "ew_top5" in at_fixture_width
    assert {"ew_top10", "ew_top20"}.isdisjoint(at_fixture_width)
    assert {"ew_top5", "ew_top10", "ew_top20"} <= declared
