"""配对自助法的年化尺度应取自案例研究声明，而非采用默认值。"""

from __future__ import annotations

import inspect

import pytest

from case_studies.utils.paired_metrics import _min_paired_n, populate_paired_metrics
from case_studies.utils.uncertainty import periods_per_year_from_setup

# 这些是已声明且不同于旧默认值 252 的频率。若新增案例研究采用其他声明值，第一项测试会自动检测到，无需再把它列入此处。
NON_DAILY = ("us_firm_characteristics", "crypto_perps_funding")


def test_annualization_defaults_to_the_case_study_declaration() -> None:
    """未指定尺度时，应使用该案例研究自身的尺度，而非其他案例研究的尺度。

    `populate_paired_metrics` 此前接收 `freq: str = "daily"` 并将其解析为 252。对于按日频年化的六个案例研究，这是正确的；但对其他案例研究而言则是错误的，而且没有任何提示：在月频案例研究中，它生成的每个 Sharpe 差值和区间都按 sqrt(252) 缩放，而非 sqrt(12)。

    本测试断言函数签名，因为调用该函数需要预先填充的注册表。默认值为 `None` 时，未指定的情况会转而读取案例声明；使用固定默认值则会重现该缺陷。
    """
    signature = inspect.signature(populate_paired_metrics)
    assert "freq" not in signature.parameters, (
        "`freq` names a cadence that only gets converted back to a number, and its "
        "literal default is what gave non-daily case studies the wrong scale"
    )
    parameter = signature.parameters["periods_per_year"]
    assert parameter.default is None, (
        "the default must be None so the case study's own "
        "evaluation.periods_per_year is read; a literal here is the old defect"
    )


@pytest.mark.parametrize("case_study", NON_DAILY)
def test_the_declaration_these_case_studies_rely_on_is_not_daily(case_study: str) -> None:
    """保护此处的前提：如果这些尺度变为 252，上方测试就无法证明任何问题。"""
    assert periods_per_year_from_setup(case_study) != 252


def test_the_minimum_length_rule_admits_a_twelve_month_holdout() -> None:
    """月频留出集按设计包含 12 个观测值，并非短序列。

    `_min_paired_n(252)` 会返回 21，因此采用旧默认值时，两个留出集配对都会被跳过，表中缺少记录且没有任何提示。这体现了该缺陷的另一面：数据不是尺度错误，而是结果缺失。
    """
    assert _min_paired_n(periods_per_year_from_setup("us_firm_characteristics")) <= 12
    assert _min_paired_n(252) == 21
