"""测试 ``utils/data_quality.py``。

固定以下契约：
- ``apply_max_symbols``：seed 确定性及边界情况；当 ``max<=0`` 或 ``max>=N`` 时
  原样返回。所有加载器都会调用该函数，非确定性会破坏依赖抽样子集的测试与 notebook
  的可复现性。
- ``check_ohlc_invariants``：正确识别 OHLC 约束违规，稳妥处理空值（TAQ 无成交 bar），
  并容忍缺失列。
"""

from __future__ import annotations

import polars as pl

from utils.data_quality import (
    apply_max_symbols,
    check_ohlc_invariants,
    describe_coverage,
    null_rate,
)


def _make_prices(symbols: list[str], n_rows: int = 3) -> pl.DataFrame:
    rows = []
    for s in symbols:
        for i in range(n_rows):
            rows.append(
                {
                    "symbol": s,
                    "timestamp": f"2024-01-{i + 1:02d}",
                    "open": 100.0 + i,
                    "high": 105.0 + i,
                    "low": 95.0 + i,
                    "close": 102.0 + i,
                    "volume": 1_000 * (i + 1),
                }
            )
    return pl.DataFrame(rows)


# -----------------------------------------------------------------------------
# apply_max_symbols
# -----------------------------------------------------------------------------


def test_apply_max_symbols_zero_is_passthrough() -> None:
    df = _make_prices(["A", "B", "C"])
    out = apply_max_symbols(df, 0)
    assert out.equals(df)


def test_apply_max_symbols_negative_is_passthrough() -> None:
    df = _make_prices(["A", "B", "C"])
    out = apply_max_symbols(df, -1)
    assert out.equals(df)


def test_apply_max_symbols_exceeds_universe_is_passthrough() -> None:
    df = _make_prices(["A", "B"])
    out = apply_max_symbols(df, 10)
    assert out.equals(df)


def test_apply_max_symbols_samples_requested_count() -> None:
    df = _make_prices(["A", "B", "C", "D", "E"])
    out = apply_max_symbols(df, 3)
    assert out["symbol"].n_unique() == 3


def test_apply_max_symbols_is_seed_deterministic() -> None:
    """相同 seed 必须得到相同子集，这是测试可复现性的基本要求。"""
    df = _make_prices(["A", "B", "C", "D", "E", "F", "G", "H"])

    first = apply_max_symbols(df, 3, seed=42)["symbol"].unique().sort().to_list()
    second = apply_max_symbols(df, 3, seed=42)["symbol"].unique().sort().to_list()
    assert first == second


def test_apply_max_symbols_different_seed_yields_different_sample() -> None:
    df = _make_prices(["A", "B", "C", "D", "E", "F", "G", "H"])

    s42 = set(apply_max_symbols(df, 3, seed=42)["symbol"].unique().to_list())
    s7 = set(apply_max_symbols(df, 3, seed=7)["symbol"].unique().to_list())
    # 当 k=3、n=8 时，两次样本至少有一个标的不同的概率很高
    assert s42 != s7


def test_apply_max_symbols_preserves_all_rows_per_symbol() -> None:
    df = _make_prices(["A", "B", "C", "D"], n_rows=5)
    out = apply_max_symbols(df, 2)
    # 函数按标的集合筛选，因此每个入选标的都应保留全部记录
    per_symbol = out.group_by("symbol").len()
    assert per_symbol["len"].to_list() == [5, 5]


def test_apply_max_symbols_sort_then_sample_is_order_invariant() -> None:
    """抽样前打乱输入顺序仍应得到相同子集。

    函数在设置随机数生成器前先对标的排序，因此加载顺序不稳定（例如 parquet 分区顺序）
    不会干扰选择结果。
    """
    df_asc = _make_prices(["A", "B", "C", "D", "E"])
    df_desc = df_asc.sort("symbol", descending=True)

    s1 = apply_max_symbols(df_asc, 2, seed=42)["symbol"].unique().sort().to_list()
    s2 = apply_max_symbols(df_desc, 2, seed=42)["symbol"].unique().sort().to_list()
    assert s1 == s2


def test_apply_max_symbols_custom_symbol_col() -> None:
    df = pl.DataFrame({"product": ["X", "Y", "Z"], "value": [1, 2, 3]})
    out = apply_max_symbols(df, 2, symbol_col="product")
    assert out["product"].n_unique() == 2


def test_apply_max_symbols_with_lazyframe_returns_lazyframe() -> None:
    df = _make_prices(["A", "B", "C", "D"])
    lf = df.lazy()
    out = apply_max_symbols(lf, 2)
    assert isinstance(out, pl.LazyFrame)
    assert out.collect()["symbol"].n_unique() == 2


# -----------------------------------------------------------------------------
# check_ohlc_invariants
# -----------------------------------------------------------------------------


def test_check_ohlc_invariants_clean_data_is_100_percent() -> None:
    df = _make_prices(["A"], n_rows=5)
    invariants = check_ohlc_invariants(df)
    # 预期 6 项检查：high_gte_low/open/close、low_lte_open/close、volume_non_negative
    assert invariants.height == 6
    assert (invariants["valid_pct"] == 100.0).all()


def test_check_ohlc_invariants_detects_high_below_low() -> None:
    df = pl.DataFrame(
        {
            "open": [100.0, 100.0],
            "high": [99.0, 105.0],  # 第一行违反 high >= low
            "low": [100.0, 95.0],
            "close": [99.5, 102.0],
            "volume": [1_000, 1_000],
        }
    )
    invariants = check_ohlc_invariants(df)
    row = invariants.filter(pl.col("check") == "high_gte_low").row(0, named=True)
    assert row["valid_pct"] == 50.0
    assert row["applicable_rows"] == 2


def test_check_ohlc_invariants_ignores_null_rows() -> None:
    """任何必需列为 null 的记录都不计入有效率分母。"""
    df = pl.DataFrame(
        {
            "open": [100.0, None, 100.0],
            "high": [105.0, None, 102.0],
            "low": [95.0, None, 95.0],
            "close": [101.0, None, 101.0],
            "volume": [1_000, 1_000, 1_000],
        }
    )
    invariants = check_ohlc_invariants(df)
    row = invariants.filter(pl.col("check") == "high_gte_low").row(0, named=True)
    assert row["applicable_rows"] == 2  # 共 3 行，其中 1 行因 null 被排除
    assert row["valid_pct"] == 100.0


def test_check_ohlc_invariants_detects_negative_volume() -> None:
    df = pl.DataFrame(
        {
            "open": [100.0],
            "high": [105.0],
            "low": [95.0],
            "close": [101.0],
            "volume": [-5],
        }
    )
    invariants = check_ohlc_invariants(df)
    row = invariants.filter(pl.col("check") == "volume_non_negative").row(0, named=True)
    assert row["valid_pct"] == 0.0


def test_check_ohlc_invariants_omits_volume_when_missing() -> None:
    df = pl.DataFrame({"open": [100.0], "high": [105.0], "low": [95.0], "close": [101.0]})
    invariants = check_ohlc_invariants(df)
    assert "volume_non_negative" not in invariants["check"].to_list()
    assert invariants.height == 5  # 仅有 5 项价格检查，不含成交量检查


def test_check_ohlc_invariants_empty_df_returns_empty_result() -> None:
    df = pl.DataFrame({"x": []})
    invariants = check_ohlc_invariants(df)
    assert invariants.height == 0


# -----------------------------------------------------------------------------
# 其他覆盖统计辅助函数
# -----------------------------------------------------------------------------


def test_describe_coverage_basic_shape() -> None:
    df = _make_prices(["A", "B"], n_rows=3)
    cov = describe_coverage(df)
    assert cov["rows"] == 6
    assert cov["assets"] == 2
    assert cov["unique_times"] == 3


def test_null_rate_reports_per_column() -> None:
    df = pl.DataFrame({"a": [1, None, 3], "b": [None, None, 3]})
    rates = null_rate(df)
    by_col = dict(zip(rates["column"], rates["null_pct"], strict=True))
    # a 的缺失率为 1/3≈33.33，b 为 2/3≈66.66
    assert round(by_col["a"], 2) == 33.33
    assert round(by_col["b"], 2) == 66.67
