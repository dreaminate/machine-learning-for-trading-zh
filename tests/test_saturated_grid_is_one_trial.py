"""结果与另一配置完全相同的配置，不构成第二次试验。

若正则化网格延伸到惩罚项已不再起作用的区域，就会提交多个配置，却只产生一个结果。在 `nasdaq100_microstructure` 的
`fwd_dir_15m` 上，C=10 和 C=100 的 L1 logistic 在两个 solver 下分别独立运行后，log loss 精确到小数点后六位都相同，
稀疏度对应的系数也相同（198 个中有 195 个非零）。整套项目中也存在同样情况：15152 个带收益数据的已登记回测里，有 375 个会与
相同 (stage, label) 下的另一项逐位完全相同；最多时有六项重复，涉及 sp500_equity_option_analytics 和
us_firm_characteristics 中从 `ols` 到 `ridge_a10.0` 的配置。

多重检验校正关注选择过程有多少次机会偶然找到高 Sharpe。与另一配置生成相同序列的配置没有提供新的机会；若将它计入 K，就会抬高
K 对应的预期最大 Sharpe，从而低估其下游所有 deflated Sharpe。
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from case_studies.utils.uncertainty import compute_cohort_metrics

PERIODS_PER_YEAR = 252
OBSERVATIONS = 400


def _frame(values: np.ndarray) -> pl.DataFrame:
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(values.size)],
            "ret": values,
        }
    )


def _cohort(*, with_repeat: bool) -> dict[str, pl.DataFrame]:
    """五个彼此不同的配置，可选择再加入一个与第一个结果完全相同的配置。

    重复项是精确副本，而非近似副本；这正是网格实际会产生的情况：两个配置收敛到同一拟合模型时，会输出完全相同的预测，因此收益序列
    逐位相同。
    """
    rng = np.random.default_rng(11)
    series = {f"bt_{i}": rng.normal(0.0006, 0.01, OBSERVATIONS) for i in range(5)}
    cohort = {name: _frame(values) for name, values in series.items()}
    if with_repeat:
        cohort["bt_repeat"] = _frame(series["bt_0"].copy())
    return cohort


def test_a_repeated_result_is_counted_once_among_the_trials() -> None:
    """cohort 中有六个配置，但校正只应视为五次试验。"""
    out = compute_cohort_metrics(_cohort(with_repeat=True), periods_per_year=PERIODS_PER_YEAR)

    assert out["k_variants_submitted"] == 6, "the configurations the cohort holds"
    assert out["k_variants"] == 5, "two configurations, one result, one trial"


def test_a_repeated_result_does_not_move_the_correction() -> None:
    """提交一个没有带来任何变化的配置，不能改变已发布数值。

    问题就在这里：修复前，第六个配置会把 K 从 5 提高到 6，进而提高零技巧 cohort 所预期达到的最大 Sharpe，并降低下方的
    deflated Sharpe，而底层证据实际上完全没有变化。
    """
    without = compute_cohort_metrics(_cohort(with_repeat=False), periods_per_year=PERIODS_PER_YEAR)
    with_repeat = compute_cohort_metrics(
        _cohort(with_repeat=True), periods_per_year=PERIODS_PER_YEAR
    )

    assert with_repeat["leader_hash"] == without["leader_hash"]
    for key in ("dsr_raw", "expected_max_sharpe_raw", "min_trl_periods_raw", "dsr_raw_pvalue"):
        assert with_repeat[key] == without[key], key


def test_a_cohort_with_no_repeat_keeps_every_configuration_as_a_trial() -> None:
    """检查前提条件：若不同变体也被合并，上面的测试仍会通过。"""
    out = compute_cohort_metrics(_cohort(with_repeat=False), periods_per_year=PERIODS_PER_YEAR)

    assert out["k_variants_submitted"] == 5
    assert out["k_variants"] == 5


def test_the_repeat_stays_in_the_cohort_it_is_a_member_of() -> None:
    """合并重复试验，不代表删除成员。

    `member_digest` 覆盖每个对齐后的成员，`k_variants_submitted` 也会计入它们。若合并时将重复项从这些字段中删除，该行就无法与读者
    从注册表中组装出的 cohort 匹配；这是另一个问题，不是本次修复的内容。
    """
    from case_studies.utils.uncertainty import cohort_member_digest

    cohort = _cohort(with_repeat=True)
    out = compute_cohort_metrics(cohort, periods_per_year=PERIODS_PER_YEAR)

    assert out["member_digest"] == cohort_member_digest(cohort.keys())
    assert out["k_variants_submitted"] == 6
    assert out["ras_n_strategies"] == 5.0, "RAS records the trials it adjusted for"


def test_a_cohort_that_tried_one_thing_reports_no_correction() -> None:
    """两个配置却只有一个结果，不构成选择。

    若不加防护，这一行比缺失还糟：`dsr_raw` 按 K=1 计算，也就是未经 deflate 的 Sharpe；而 MP 和 ER estimator 会拒绝单个策略，
    并在旁边留下 NULL。读者会将唯一有值的列误认为校正后的结果。
    """
    rng = np.random.default_rng(3)
    values = rng.normal(0.0005, 0.01, OBSERVATIONS)
    cohort = {"bt_a": _frame(values), "bt_b": _frame(values.copy())}

    assert compute_cohort_metrics(cohort, periods_per_year=PERIODS_PER_YEAR) == {}
