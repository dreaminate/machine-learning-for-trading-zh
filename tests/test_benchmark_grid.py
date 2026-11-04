"""已提交的 benchmark 必须基于其指标年化所采用的网格。

nasdaq100_microstructure benchmark 基于 15 分钟网格构建，并按
``periods_per_year: 252`` 年化；其指标因此被低估 ``sqrt(6537/252)`` = 5.1x。由于回测器会先
将数据聚合为日频再计算，``18_strategy_analysis`` 中的每项比较都因此夸大了策略表现。三个逐标签文件
实际上也是同一序列：``fwd_ret_5m.parquet`` 和 ``fwd_ret_15m.parquet`` 是字节完全一致的 frame，
所以 5 分钟策略被拿来与 15 分钟 benchmark 比较。

请用 ``scripts/build_benchmark.py`` 重新生成这些文件，不要直接编辑。
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[1]
BENCHMARKS = sorted((REPO / "case_studies").glob("*/benchmark/*.json"))


def _ids(paths):
    return [f"{p.parents[1].name}/{p.stem}" for p in paths]


@pytest.mark.parametrize("meta_path", BENCHMARKS, ids=_ids(BENCHMARKS))
def test_benchmark_is_one_row_per_session(meta_path: Path) -> None:
    """按日频年化需要日频序列：每个日历日期一行。"""
    frame = pl.read_parquet(meta_path.with_suffix(".parquet"))
    ts = frame["timestamp"]
    # 即使不同的 TIMESTAMPS 数量等于行数也不能证明什么——每个日内 bar 都有唯一时间戳。
    # 我们要验证的是每个日历 DATE 只有一行。
    dates = ts if ts.dtype == pl.Date else ts.dt.date()
    assert dates.n_unique() == frame.height, (
        f"{meta_path.parent.parent.name}/{meta_path.stem}: {frame.height} rows over "
        f"{dates.n_unique()} distinct dates, so this is an intraday series. Its metrics "
        f"are annualized at periods_per_year, which the backtester applies to a daily "
        f"grid - the two are not comparable. Rebuild with scripts/build_benchmark.py."
    )


@pytest.mark.parametrize("meta_path", BENCHMARKS, ids=_ids(BENCHMARKS))
def test_benchmark_metrics_describe_their_own_parquet(meta_path: Path) -> None:
    """``n_periods`` 必须统计文件中的实际行数。"""
    meta = json.loads(meta_path.read_text())
    frame = pl.read_parquet(meta_path.with_suffix(".parquet"))
    overall = meta.get("by_period", {}).get("overall")
    if overall is None or overall.get("n_periods") is None:
        pytest.skip("no stratified overall block")
    assert overall["n_periods"] == frame.height, (
        f"{meta_path.stem}: JSON says {overall['n_periods']} periods, parquet has "
        f"{frame.height} rows."
    )


def test_labels_of_one_case_study_do_not_share_a_benchmark_series() -> None:
    """两个标签可以使用相同的日频网格，但不能因为持有同一份日内 frame 而看起来一致。

    已提交的 nasdaq 文件完全相同，是因为三者都是同一份 15 分钟序列，而非这些标签确实一致。日频 frame 完全相同没有问题；
    有问题的是 frame 完全相同，但各自的 JSON 声明了不同 horizon，且网格不是日频；第一项测试已会拒绝这种情况。
    本测试固定的是较弱的性质：每一对已提交文件至少要在 period 数量上保持一致。
    """
    by_cs: dict[str, list[Path]] = {}
    for p in BENCHMARKS:
        by_cs.setdefault(p.parents[1].name, []).append(p)
    for cs, paths in by_cs.items():
        heights = {p.stem: pl.read_parquet(p.with_suffix(".parquet")).height for p in paths}
        metas = {p.stem: json.loads(p.read_text()) for p in paths}
        for stem, h in heights.items():
            declared = metas[stem].get("by_period", {}).get("overall", {}).get("n_periods")
            assert declared in (None, h), f"{cs}/{stem}: {declared} declared against {h} rows"


# --------------------------------------------------------------------------------------
# 拆股处理。NASDAQ-100 分钟归档中的 `last_trade_price` 未经调整，因此，收盘到收盘的收益会跨越公司行动：
# AAPL 在 2020-08-28 收于 499.23，在 2020-08-31 收于 129.04；三天后 TSLA 进行 5:1 拆股。
# 这些变化都落在验证窗口内，若直接读取，会产生 -74% 和 -80% 的单期收益。
# --------------------------------------------------------------------------------------

import sys

sys.path.insert(0, str(REPO / "scripts"))


def _one_symbol(dates, closes, *, factor=None):
    return pl.DataFrame(
        {
            "symbol": ["X"] * len(dates),
            "date": dates,
            "close": closes,
            "adj_close": closes if factor is None else [c * f for c, f in zip(closes, factor)],
            "adj_factor": [None] * len(dates) if factor is None else factor,
        }
    )


def test_a_four_for_one_split_is_not_a_loss_when_a_factor_covers_it() -> None:
    """`close * adj_factor` 在拆股前后必须保持连续。"""
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 8, 27), dt.date(2020, 8, 28), dt.date(2020, 8, 31)]
    # 投资价值不变，随后发生 4:1 拆股：原始价格降为四分之一，factor 增为四倍。
    frame = _one_symbol(dates, [500.0, 500.0, 125.0], factor=[8.0, 8.0, 32.0])
    ew = _equal_weight_daily(frame)
    assert ew.height == 2
    assert ew["ew_return"].abs().max() < 1e-9, (
        f"an unchanged investment value produced a return of {ew['ew_return'].to_list()}"
    )


def test_a_split_in_an_unadjusted_symbol_leaves_the_cross_section() -> None:
    """没有可用 factor 时，应丢弃拆股所在的交易时段，而不是将其计入。"""
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 8, 27), dt.date(2020, 8, 28), dt.date(2020, 8, 31)]
    frame = _one_symbol(dates, [500.0, 500.0, 125.0])
    ew = _equal_weight_daily(frame)
    assert ew.height == 1, f"expected the split session to be dropped, got {ew.to_dicts()}"
    assert abs(ew["ew_return"][0]) < 1e-9


def test_a_genuine_crash_is_not_mistaken_for_a_split() -> None:
    """-40% 的单期变化属于价格变动，而非公司行动，必须保留在面板中。"""
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 3, 11), dt.date(2020, 3, 12)]
    frame = _one_symbol(dates, [100.0, 60.0])
    ew = _equal_weight_daily(frame)
    assert ew.height == 1, "a genuine -40% session was dropped as a split"
    assert ew["ew_return"][0] == pytest.approx(-0.4)


def test_a_factor_coverage_boundary_produces_no_return() -> None:
    """调整价与原始价格采用不同尺度，绝不能彼此相除。

    若逐行回退到原始收盘价，当某个 symbol 的 factor 覆盖从中途开始、提前结束或存在缺口时，
    就会出现调整价除以未调整价格的情况。收盘价均为 100、factor 为 [8, null, 8] 时，会计算出 -87.5% 后再 +700%；
    残余拆股筛查也无法发现，因为原始价格比率恰好为 1。
    """
    import datetime as dt

    from build_benchmark import _equal_weight_daily

    dates = [dt.date(2020, 1, 2), dt.date(2020, 1, 3), dt.date(2020, 1, 6)]
    frame = pl.DataFrame(
        {
            "symbol": ["X", "X", "X"],
            "date": dates,
            "close": [100.0, 100.0, 100.0],
            "adj_close": [800.0, 100.0, 800.0],
            "adj_factor": [8.0, None, 8.0],
        }
    )
    ew = _equal_weight_daily(frame)
    assert ew.height == 0, (
        "both pairs straddle a factor-coverage boundary and neither can be priced; got "
        f"{ew.to_dicts()}"
    )
