"""预热前缀为运行所交易的股票池补充历史，而不负责选择股票池。

调用方声明 ``warmup_periods`` 时，``load_backtest_prices_for`` 会把 ``start_date`` 向过去推，使滚动波动率配置器在首次再平衡前获得历史。``max_symbols`` 保留行数最多的实体；若在预热扩展后的面板上按此缩减，就会让预热决定*哪些*标的被保留：窗口前有报价、窗口内数据稀疏的标的，会排在只在窗口内有报价的标的之前。

于是，同一链路的两个阶段虽然缩减到相同数量，得到的集合却不同。``sp500_equity_option_analytics/14_backtest`` 根据规范窗口声明股票池，并把摘要写入 ``backtest_hash``；``16_risk_management`` 用配置器预热期加载同一标签，再检查声明与其自身面板是否一致。2026-09-09，检查报告“Declared 21 symbols (digest 029b8ccd0047), panel holds 21 (digest 99ec40e8286d)”并停止运行，正是在履行职责；否则，该组合就会登记在描述另一个组合的身份下。

只有缩减范围的运行会走到这里；生产运行传入 ``max_symbols=0``。
"""

from __future__ import annotations

import pytest

CASE_STUDY = "sp500_equity_option_analytics"
LABEL = "fwd_dir_10d"
MAX_SYMBOLS = 21
WARMUP_PERIODS = 126


@pytest.fixture
def panels():
    pl = pytest.importorskip("polars")
    from case_studies.utils.backtest_loaders import load_backtest_prices_for

    try:
        windowed = load_backtest_prices_for(
            CASE_STUDY, LABEL, split="validation", max_symbols=MAX_SYMBOLS
        )
        warmed = load_backtest_prices_for(
            CASE_STUDY,
            LABEL,
            split="validation",
            warmup_periods=WARMUP_PERIODS,
            max_symbols=MAX_SYMBOLS,
        )
        unreduced = load_backtest_prices_for(CASE_STUDY, LABEL, split="validation")
        warmed_unreduced = load_backtest_prices_for(
            CASE_STUDY, LABEL, split="validation", warmup_periods=WARMUP_PERIODS
        )
    except (FileNotFoundError, KeyError) as exc:
        pytest.skip(f"no {CASE_STUDY} price panel on this checkout: {exc}")
    del pl
    return windowed, warmed, unreduced, warmed_unreduced


def test_the_reduction_actually_bites_on_this_panel(panels) -> None:
    """否则，下方测试会在所有标的都被保留的面板上直接通过。"""
    windowed, _, unreduced, _ = panels

    assert windowed["symbol"].n_unique() == MAX_SYMBOLS
    assert unreduced["symbol"].n_unique() > MAX_SYMBOLS, (
        "the panel is no wider than the cap, so nothing is being chosen and a set "
        "mismatch could not arise either way"
    )


def test_the_warmup_read_trades_the_universe_the_windowed_read_declares(panels) -> None:
    from case_studies.utils.backtest_presets import traded_universe_declaration

    windowed, warmed, _, _ = panels

    assert (
        traded_universe_declaration(warmed)["digest"]
        == traded_universe_declaration(windowed)["digest"]
    )


def test_the_cap_does_not_shorten_the_warmup(panels) -> None:
    """缩减股票池不能破坏预热的用途。

    比较对象是*未缩减的预热后*读取结果，而非仅覆盖原窗口的结果。预热能回溯多远取决于面板在窗口之前有多少历史，而 CI 夹具没有这些历史：其首个交易时段就是窗口首日。因此严格断言 `warmed.min() < windowed.min()` 会在没有缺陷的情况下失败，反映的只是夹具形态。比较两个预热后的读取结果，才是在检查标的上限可能出错的地方：缩减股票池是否同时缩短了历史。
    """
    windowed, warmed, _, warmed_unreduced = panels

    assert warmed["timestamp"].min() == warmed_unreduced["timestamp"].min()
    assert warmed["timestamp"].min() <= windowed["timestamp"].min()
    assert warmed["timestamp"].max() == windowed["timestamp"].max()


def test_the_warmup_reaches_back_where_the_panel_has_history(panels) -> None:
    """另一半要求只在确有可回溯历史时成立。

    若面板首个交易时段就是窗口首日，应跳过而非放宽要求。跳过原因会说明测量的是哪个面板，使缺少断言不会被误读为检查通过。
    """
    windowed, warmed, _, warmed_unreduced = panels

    if warmed_unreduced["timestamp"].min() >= windowed["timestamp"].min():
        pytest.skip(
            f"{CASE_STUDY} holds no session before {windowed['timestamp'].min()}, so a "
            f"{WARMUP_PERIODS}-period warmup has nothing to reach back to"
        )
    assert warmed["timestamp"].min() < windowed["timestamp"].min()
