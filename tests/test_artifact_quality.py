"""阶段输出概况必须捕捉到、但空值检查无法发现的问题。"""

from __future__ import annotations

from datetime import date, datetime

import polars as pl
import pytest

from case_studies.utils.artifact_quality import (
    coverage_against,
    explain_column_gaps,
    explain_missing,
    flag_columns,
    profile_columns,
    quality_report,
)


def _panel(symbols: list[str], n: int, *, value: float = 0.01) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [s for s in symbols for _ in range(n)],
            "timestamp": list(range(n)) * len(symbols),
            "fwd_ret": [value] * (n * len(symbols)),
        }
    )


def test_a_complete_frame_that_is_a_thousandth_of_the_universe_reports_the_shortfall():
    """整个模块就是为捕捉这种失效而存在：没有空值，数据却几乎为空。

    某阶段只产出 10 行，而应产出的行数为 10,000 时，每个值级检查都会通过，因为这 10 个值都正常。只有覆盖率能发现缺口。
    """
    expected = _panel([f"S{i:03d}" for i in range(100)], 100)
    produced = _panel(["S000"], 10)

    profile = profile_columns(produced, key_columns=["symbol", "timestamp"])
    assert profile.filter(pl.col("column") == "fwd_ret")["n_null"].item() == 0

    coverage = coverage_against(produced, expected, keys=["symbol", "timestamp"])["summary"]
    assert coverage["expected"].item() == 10_000
    assert coverage["produced"].item() == 10
    assert coverage["missing"].item() == 9_990
    assert coverage["coverage"].item() == 0.001


def test_missing_keys_separate_an_absent_symbol_from_an_interior_hole():
    """仅凭比例无法区分样本范围受限和预热期，键值可以。"""
    expected = _panel(["AAA", "BBB"], 10)
    # AAA 完全缺失；BBB 缺少最早的三个时间戳。
    produced = expected.filter((pl.col("symbol") == "BBB") & (pl.col("timestamp") >= 3))

    missing = coverage_against(produced, expected, keys=["symbol", "timestamp"])["missing"]
    per_symbol = dict(missing.group_by("symbol").len().sort("symbol").iter_rows())
    assert per_symbol == {"AAA": 10, "BBB": 3}
    assert set(produced["symbol"].unique()) == {"BBB"}


def test_a_column_produced_but_never_owed_is_reported_rather_than_ignored():
    expected = _panel(["AAA"], 3)
    produced = _panel(["AAA", "ZZZ"], 3)

    coverage = coverage_against(produced, expected, keys=["symbol", "timestamp"])["summary"]
    assert coverage["missing"].item() == 0
    assert coverage["unexpected"].item() == 3


def test_nulls_and_infinities_are_counted_apart():
    """缺失观测与计算溢出的原因不同。"""
    frame = pl.DataFrame({"symbol": ["A"] * 4, "x": [1.0, None, float("inf"), float("nan")]})
    row = profile_columns(frame, key_columns=["symbol"]).row(0, named=True)
    assert row["n_null"] == 1
    assert row["n_nonfinite"] == 2
    assert row["n_distinct"] == 1


def test_a_legitimately_zero_heavy_column_is_not_flagged_and_a_constant_one_is():
    """方向标签中零值占一半很常见；所有行取值相同则不正常。"""
    frame = pl.DataFrame(
        {
            "direction": [0.0, 1.0] * 50,
            "always_one": [1.0] * 100,
        }
    )
    flags = flag_columns(profile_columns(frame))
    flagged = dict(flags.select("column", "why").iter_rows())
    assert "direction" not in flagged
    assert "constant over every row" in flagged["always_one"]


def test_an_infinity_is_flagged_even_when_every_threshold_is_relaxed():
    frame = pl.DataFrame({"x": [1.0, 2.0, float("inf")]})
    flags = flag_columns(
        profile_columns(frame),
        rules={"null_share": 1.0, "zero_share": 1.0, "tail_ratio": 1e9},
    )
    assert flags.height == 1
    assert "non-finite" in flags["why"].item()


def test_quality_report_carries_coverage_only_when_a_universe_is_declared():
    frame = _panel(["AAA"], 5)
    assert "coverage_summary" not in quality_report(
        frame, name="x", key_columns=["symbol", "timestamp"]
    )
    with_universe = quality_report(
        frame,
        name="x",
        key_columns=["symbol", "timestamp"],
        expected=_panel(["AAA", "BBB"], 5),
    )
    assert with_universe["coverage_summary"]["coverage"].item() == 0.5


def test_a_key_dtype_mismatch_is_named_rather_than_silently_making_everything_missing():
    """在 sp500_equity_option_analytics 中测得：标签产物将 ``timestamp`` 设为 Date，预测集合将其设为 Datetime；两者执行 anti-join 会把所有声明的行都报告为缺失。"""
    expected = pl.DataFrame({"symbol": ["A"], "timestamp": [date(2020, 1, 1)]})
    produced = pl.DataFrame({"symbol": ["A"], "timestamp": [datetime(2020, 1, 1)]})

    with pytest.raises(ValueError, match="key dtypes differ"):
        coverage_against(produced, expected, keys=["symbol", "timestamp"])


def _span(symbol: str, first: int, last: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"symbol": [symbol] * (last - first + 1), "timestamp": list(range(first, last + 1))}
    )


def test_a_burn_in_and_an_interior_hole_are_the_same_percentage_and_different_findings():
    """seoa 两个特征阶段中的实测问题，正是此分类器要识别的失效。

    ``04_model_based_features`` 和 ``03_financial_features`` 都覆盖标签样本的 76%。前者在每只证券序列开头设有声明的 252-session 估计预热期；后者则在证券报价区间中间缺失了整年数据。
    覆盖率无法区分这两种情况，因此必须由 ``explain_missing`` 判断。
    """
    expected = pl.concat([_span("AAA", 0, 99), _span("BBB", 0, 99)])
    burn_in = pl.concat([_span("AAA", 24, 99), _span("BBB", 24, 99)])
    holes = pl.concat(
        [_span("AAA", 0, 11), _span("AAA", 36, 99), _span("BBB", 0, 11), _span("BBB", 36, 99)]
    )

    for produced in (burn_in, holes):
        coverage = coverage_against(produced, expected, keys=["symbol", "timestamp"])["summary"]
        assert coverage["coverage"].item() == 0.76

    declared = {"leading": (24, "24-session estimation burn-in")}
    clean = explain_missing(
        coverage_against(burn_in, expected, keys=["symbol", "timestamp"])["missing"],
        burn_in,
        entity="symbol",
        session="timestamp",
        expected=declared,
    )
    assert clean["summary"]["where"].to_list() == ["leading"]
    assert clean["summary"]["excess_keys"].item() == 0
    assert clean["residual"].height == 0

    broken = explain_missing(
        coverage_against(holes, expected, keys=["symbol", "timestamp"])["missing"],
        holes,
        entity="symbol",
        session="timestamp",
        expected=declared,
    )
    by_position = dict(broken["summary"].select("where", "n_keys").iter_rows())
    assert by_position == {"interior": 48}
    assert broken["summary"]["why"].item() == "not declared"


def test_an_entity_with_no_produced_row_is_absent_rather_than_leading():
    """样本范围受限不等于预热期，但比例会把它误读为预热期。"""
    expected = pl.concat([_span("AAA", 0, 9), _span("GONE", 0, 9)])
    produced = _span("AAA", 0, 9)

    ex = explain_missing(
        coverage_against(produced, expected, keys=["symbol", "timestamp"])["missing"],
        produced,
        entity="symbol",
        session="timestamp",
    )
    assert dict(ex["summary"].select("where", "n_keys").iter_rows()) == {"absent": 10}


def test_an_unbounded_expectation_explains_a_position_without_pretending_to_bound_it():
    """seoa 的区间内部缺口：波动率曲面未给出 ATM IV，也没有 session 计数说明缺少多少期。"""
    expected = pl.concat([_span("AAA", 0, 9), _span("BBB", 0, 9)])
    produced = pl.concat([_span("AAA", 0, 9), _span("BBB", 0, 2), _span("BBB", 8, 9)])

    ex = explain_missing(
        coverage_against(produced, expected, keys=["symbol", "timestamp"])["missing"],
        produced,
        entity="symbol",
        session="timestamp",
        expected={"interior": (None, "the surface quotes nothing there")},
    )
    row = ex["summary"].row(0, named=True)
    assert row["where"] == "interior"
    assert row["n_keys"] == 5
    assert row["entities_over"] == 0
    assert ex["residual"].height == 0


def test_a_compound_entity_is_one_entity():
    """sp500_options 的键为 (symbol, instrument_id, timestamp)，cme_futures 的键为 (product, position, timestamp)。如果只按第一列分类，就会把一个合约的预热期误判为另一个合约的区间内部缺口，因为两者共享同一标的，却各有自己的生命周期。"""
    rows = []
    for instrument, first in (("C1", 0), ("C2", 5)):
        for t in range(10):
            rows.append({"symbol": "AAA", "instrument_id": instrument, "timestamp": t})
    expected = pl.DataFrame(rows)
    produced = expected.filter(
        ((pl.col("instrument_id") == "C1") & (pl.col("timestamp") >= 2))
        | ((pl.col("instrument_id") == "C2") & (pl.col("timestamp") >= 7))
    )

    keys = ["symbol", "instrument_id", "timestamp"]
    ex = explain_missing(
        coverage_against(produced, expected, keys=keys)["missing"],
        produced,
        entity=["symbol", "instrument_id"],
        session="timestamp",
    )
    # 两个合约都存在前置预热期；都没有区间内部缺口。
    assert dict(ex["summary"].select("where", "n_keys").iter_rows()) == {"leading": 9}
    assert ex["summary"]["n_entities"].item() == 2


def test_an_entity_column_named_like_the_classification_does_not_collide():
    """cme_futures 的键为 (product, position)，其中 `position` 表示合约在曲线中的位置。分类列必须使用面板中尚未占用的名称，否则 group_by 会抛出 DuplicateError，导致整个区块在运行时失败。"""
    rows = [{"product": "CL", "position": 0, "timestamp": t} for t in range(10)] + [
        {"product": "CL", "position": 1, "timestamp": t} for t in range(10)
    ]
    expected = pl.DataFrame(rows)
    produced = expected.filter(pl.col("timestamp") < 8)

    ex = explain_missing(
        coverage_against(produced, expected, keys=["product", "position", "timestamp"])["missing"],
        produced,
        entity=["product", "position"],
        session="timestamp",
        expected={"trailing": (2, "2-settlement horizon")},
    )
    assert "where" in ex["classified"].columns
    assert ex["summary"]["where"].to_list() == ["trailing"]
    assert ex["summary"]["excess_keys"].item() == 0


def _dense_panel_with_burnin(n_symbols: int, n: int, burnin: int) -> pl.DataFrame:
    """每个键都有一行，而 fitted 列在估计窗口内为空值。"""
    symbols = [f"S{i}" for i in range(n_symbols)]
    return pl.DataFrame(
        {
            "symbol": [s for s in symbols for _ in range(n)],
            "timestamp": list(range(n)) * n_symbols,
            "fitted": [None if t < burnin else 1.0 for _ in symbols for t in range(n)],
        }
    )


def test_full_key_coverage_hides_a_column_that_is_null_for_a_fifth_of_the_panel():
    """stage-04 的数据形态：coverage_against 能看到每个键都有一行，却看不到列值。

    滚动拟合会写入键值，并让估计窗口中的值保持为空。键覆盖率为 100%，因此只有逐列检查才能发现缺口。
    """
    frame = _dense_panel_with_burnin(5, 100, burnin=20)
    coverage = coverage_against(
        frame, frame.select("symbol", "timestamp"), keys=["symbol", "timestamp"]
    )
    assert coverage["summary"].row(0, named=True)["missing"] == 0

    gaps = explain_column_gaps(frame, columns=["fitted"], entity="symbol", session="timestamp")
    per_column = gaps["per_column"].row(0, named=True)
    assert per_column["n_null"] == 100
    assert per_column["coverage"] == pytest.approx(0.8)


def test_a_declared_burn_in_empties_the_per_column_residual_and_an_interior_hole_does_not():
    burn_in = _dense_panel_with_burnin(5, 100, burnin=20)
    declared = {"fitted": {"leading": (20, "20-session estimation window")}}

    explained = explain_column_gaps(
        burn_in, columns=["fitted"], entity="symbol", session="timestamp", expected=declared
    )
    assert explained["residual"].height == 0
    assert explained["summary"].row(0, named=True)["where"] == "leading"

    holed = burn_in.with_columns(
        pl.when(pl.col("timestamp").is_between(50, 69))
        .then(None)
        .otherwise(pl.col("fitted"))
        .alias("fitted")
    )
    assert holed["fitted"].null_count() == burn_in["fitted"].null_count() + 100
    scattered = explain_column_gaps(
        holed, columns=["fitted"], entity="symbol", session="timestamp", expected=declared
    )
    assert scattered["residual"].height == 100
    assert set(scattered["summary"]["where"]) == {"leading", "interior"}


def test_each_column_is_declared_on_its_own_terms():
    """同一产物中的两类数据缺失了不同的行，因此不能用同一预算覆盖两者。"""
    frame = _dense_panel_with_burnin(4, 60, burnin=10).with_columns(
        pl.when(pl.col("timestamp") < 30).then(None).otherwise(2.0).alias("late_series")
    )
    gaps = explain_column_gaps(
        frame,
        columns=["fitted", "late_series"],
        entity="symbol",
        session="timestamp",
        expected={
            "fitted": {"leading": (10, "10-session estimation window")},
            "late_series": {"leading": (30, "the series does not start until session 30")},
        },
    )
    assert gaps["residual"].height == 0
    assert set(gaps["summary"]["column"]) == {"fitted", "late_series"}

    under_declared = explain_column_gaps(
        frame,
        columns=["fitted", "late_series"],
        entity="symbol",
        session="timestamp",
        expected={"fitted": {"leading": (10, "10-session estimation window")}},
    )
    assert set(under_declared["residual"]["column"]) == {"late_series"}
