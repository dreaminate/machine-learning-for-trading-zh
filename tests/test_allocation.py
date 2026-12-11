"""case_studies/utils/allocation.py 的 portfolio weight 契约测试。

这些 allocator 位于模型预测和 backtest engine 之间。此处若出现未被发现的回归，会破坏所有 Ch17+ 结果。

测试固定的是*结构性*契约，而不是精确数值：

- long-only 权重在每个 timestamp 上的总和为 1。
- long-only 权重均为非负值。
- long/short 权重满足 dollar-neutral（net ≈ 0），gross leverage 在 inverse-vol / risk-parity / HRP 下约为 2，在 MVO 下约为 1。
- 资产数量足够时，每一侧恰好选择 ``top_k`` 个资产。
- 输出列按预期顺序排列：``[timestamp, symbol, weight]``。

精确的 MVO 数值由 SLSQP 计算，可能随 scipy 版本变化，因此数值断言采用较宽的容差（gross、net、数量），而不固定每个资产的权重。

``synthetic_panel`` fixture 会生成 8 个 symbols、300 个日期的随机游走价格。MVO 需要完整的 lookback window（126 天）；HRP 需要 ``vol_window``
（63 天）。fixture 在 rebalance timestamp 之前提供了足够的预热期，满足两个 allocator 的需求。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils.allocation import (
    compute_hrp_weights,
    compute_inverse_vol_weights,
    compute_mvo_weights,
    compute_risk_parity_weights,
)

# -----------------------------------------------------------------------------
# Fixtures（测试数据）
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_panel() -> tuple[pl.DataFrame, pl.DataFrame]:
    """返回 8 个 symbols × 300 天、包含 3 个 rebalance date 的（predictions，prices）。

    价格为带有资产特定波动率的几何随机游走（因此 inverse-vol 会产生可区分的权重）。score 按 symbol id 递增（S0..S7），使 top_k 选择结果可确定。
    """
    rng = np.random.default_rng(42)
    n_symbols = 8
    n_dates = 300
    symbols = [f"S{i}" for i in range(n_symbols)]
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 12, 31), "1d", eager=True)[:n_dates]

    vols = 0.005 + 0.005 * np.arange(n_symbols) / n_symbols  # 0.5% to ~1%
    shocks = rng.normal(0.0, vols[None, :], (n_dates, n_symbols))
    prices = 100.0 * np.exp(np.cumsum(shocks, axis=0))

    price_rows: list[dict] = []
    for i, t in enumerate(ts):
        for j, s in enumerate(symbols):
            price_rows.append({"timestamp": t, "symbol": s, "close": float(prices[i, j])})
    prices_df = pl.DataFrame(price_rows)

    pred_dates = ts[-3:]
    pred_rows: list[dict] = []
    for t in pred_dates:
        for j, s in enumerate(symbols):
            pred_rows.append({"timestamp": t, "symbol": s, "y_score": float(j)})
    predictions = pl.DataFrame(pred_rows)

    return predictions, prices_df


# -----------------------------------------------------------------------------
# 共用契约检查
# -----------------------------------------------------------------------------


def _assert_output_shape(out: pl.DataFrame) -> None:
    assert set(out.columns) == {"timestamp", "symbol", "weight"}


def _assert_long_only_sums_to_1(out: pl.DataFrame) -> None:
    per_date = out.group_by("timestamp").agg(pl.col("weight").sum().alias("s")).sort("timestamp")
    for s in per_date["s"].to_list():
        assert abs(s - 1.0) < 1e-6, per_date


def _assert_non_negative(out: pl.DataFrame) -> None:
    assert (out["weight"] < 0).sum() == 0


def _assert_dollar_neutral(out: pl.DataFrame, gross_target: float) -> None:
    per_date = (
        out.group_by("timestamp")
        .agg(
            net=pl.col("weight").sum(),
            gross=pl.col("weight").abs().sum(),
        )
        .sort("timestamp")
    )
    for net, gross in zip(per_date["net"].to_list(), per_date["gross"].to_list(), strict=True):
        assert abs(net) < 1e-6, f"long-short should net to 0, got {net}"
        assert abs(gross - gross_target) < 1e-6, f"expected gross={gross_target}, got {gross}"


def _assert_top_k_selected(out: pl.DataFrame, top_k: int) -> None:
    per_date = (
        out.group_by("timestamp").agg(n=pl.col("symbol").count()).sort("timestamp")["n"].to_list()
    )
    for n in per_date:
        assert n == top_k, f"expected {top_k} selected, got {n}"


# -----------------------------------------------------------------------------
# compute_inverse_vol_weights 检查
# -----------------------------------------------------------------------------


def test_inverse_vol_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=4)
    _assert_output_shape(out)
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)
    _assert_top_k_selected(out, top_k=4)


def test_inverse_vol_picks_top_k_by_score(synthetic_panel) -> None:
    """score 按 S0..S7 递增，因此 top 4 应为 S4..S7。"""
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=4)
    assert set(out["symbol"].unique().to_list()) == {"S4", "S5", "S6", "S7"}


def test_inverse_vol_long_short_is_dollar_neutral(synthetic_panel) -> None:
    """long/short 模式下 top_k=3 → 3 个多头 @ +w_i、3 个空头 @ -w_j，gross≈2（两侧各为 1）。"""
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=3, long_short=True)
    _assert_dollar_neutral(out, gross_target=2.0)


def test_inverse_vol_produces_nonuniform_weights(synthetic_panel) -> None:
    """权重按 1/σ 归一化——所选资产的波动率各不相同，因此权重不能退化为等权（top_k=4 时为 0.25）。"""
    predictions, prices = synthetic_panel
    out = compute_inverse_vol_weights(predictions, prices, top_k=4)
    last_ts = out["timestamp"].max()
    slice_ = out.filter(pl.col("timestamp") == last_ts)
    weights = np.array(slice_["weight"].to_list())
    # 权重范围应有实际差异（spread > 1%）。
    assert weights.max() - weights.min() > 0.01


def test_inverse_vol_deterministic(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    a = compute_inverse_vol_weights(predictions, prices, top_k=4)
    b = compute_inverse_vol_weights(predictions, prices, top_k=4)
    assert a.sort("timestamp", "symbol").equals(b.sort("timestamp", "symbol"))


# -----------------------------------------------------------------------------
# compute_risk_parity_weights 检查
# -----------------------------------------------------------------------------


def test_risk_parity_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_risk_parity_weights(predictions, prices, top_k=4)
    _assert_output_shape(out)
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)
    _assert_top_k_selected(out, top_k=4)


def test_risk_parity_long_short_is_dollar_neutral(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_risk_parity_weights(predictions, prices, top_k=3, long_short=True)
    _assert_dollar_neutral(out, gross_target=2.0)


def test_risk_parity_assigns_less_to_high_vol_than_inverse_vol(synthetic_panel) -> None:
    """risk-parity 使用 1/σ^1.5（惩罚强于 inverse-vol 的 1/σ）。

    高波动资产在 risk-parity 中的相对权重应*低于* inverse-vol。
    """
    predictions, prices = synthetic_panel
    iv = compute_inverse_vol_weights(predictions, prices, top_k=4)
    rp = compute_risk_parity_weights(predictions, prices, top_k=4)
    last_ts = iv["timestamp"].max()
    iv_weights = dict(
        zip(
            iv.filter(pl.col("timestamp") == last_ts)["symbol"].to_list(),
            iv.filter(pl.col("timestamp") == last_ts)["weight"].to_list(),
            strict=True,
        )
    )
    rp_weights = dict(
        zip(
            rp.filter(pl.col("timestamp") == last_ts)["symbol"].to_list(),
            rp.filter(pl.col("timestamp") == last_ts)["weight"].to_list(),
            strict=True,
        )
    )
    # S7 是所选资产中波动率最高的，因此 risk-parity 对它的权重应低于 inverse-vol。
    assert rp_weights["S7"] < iv_weights["S7"]


def test_risk_parity_deterministic(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    a = compute_risk_parity_weights(predictions, prices, top_k=4)
    b = compute_risk_parity_weights(predictions, prices, top_k=4)
    assert a.sort("timestamp", "symbol").equals(b.sort("timestamp", "symbol"))


@pytest.mark.parametrize(
    "allocator",
    [compute_inverse_vol_weights, compute_risk_parity_weights],
)
def test_volatility_fallback_never_uses_future_prediction_timestamps(allocator) -> None:
    """追加未来 decision 不得改变已经输出的权重。"""
    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 6), "1d", eager=True)
    prices = pl.DataFrame(
        {
            "timestamp": list(dates) * 2 + list(dates[2:]),
            "symbol": ["A"] * 6 + ["B"] * 6 + ["C"] * 4,
            "ret": [0.01, -0.01, 0.01, -0.01, 0.01, -0.01]
            + [0.05, -0.05, 0.05, -0.05, 0.05, -0.05]
            + [0.20, -0.20, 0.20, -0.20],
        }
    )
    early = pl.DataFrame(
        {
            "timestamp": [dates[2]] * 3,
            "symbol": ["A", "B", "C"],
            "y_score": [3.0, 2.0, 1.0],
        }
    )
    future = pl.DataFrame(
        {
            "timestamp": [dates[-1]] * 3,
            "symbol": ["A", "B", "C"],
            "y_score": [3.0, 2.0, 1.0],
        }
    )

    prefix = allocator(early, prices, top_k=3, vol_window=3).sort("timestamp", "symbol")
    full = (
        allocator(pl.concat([early, future]), prices, top_k=3, vol_window=3)
        .filter(pl.col("timestamp") == dates[2])
        .sort("timestamp", "symbol")
    )

    assert prefix.equals(full)


@pytest.mark.parametrize(
    "allocator",
    [compute_inverse_vol_weights, compute_risk_parity_weights],
)
def test_missing_vol_fill_is_point_in_time(allocator) -> None:
    start = date(2020, 1, 1)
    early = start + timedelta(days=2)
    late = start + timedelta(days=5)
    symbols = ["A", "B", "C"]
    predictions = pl.DataFrame(
        {
            "timestamp": [early] * 3 + [late] * 3,
            "symbol": symbols + symbols,
            "y_score": [3.0, 2.0, 1.0] * 2,
        }
    )

    def prices(perturb_future: bool) -> pl.DataFrame:
        returns = {
            "A": [None, 0.01, 0.02, 0.03, -0.02, 0.01],
            "B": [0.01, 0.03, -0.01, 0.02, 0.01, -0.02],
            "C": [-0.02, 0.01, 0.04, -0.01, 0.02, 0.03],
        }
        if perturb_future:
            returns["B"][3:] = [0.60, -0.55, 0.70]
            returns["C"][3:] = [-0.40, 0.50, -0.65]
        rows = [
            {"timestamp": start + timedelta(days=index), "symbol": symbol, "ret": values[index]}
            for symbol, values in returns.items()
            for index in range(6)
            if values[index] is not None
        ]
        return pl.DataFrame(rows)

    def early_weights(price_frame: pl.DataFrame) -> np.ndarray:
        return (
            allocator(predictions, price_frame, top_k=3, vol_window=3)
            .filter(pl.col("timestamp") == early)
            .sort("symbol")["weight"]
            .to_numpy()
        )

    base = early_weights(prices(False))
    future_perturbed = early_weights(prices(True))
    np.testing.assert_allclose(base, future_perturbed, atol=1e-15, rtol=0.0)


@pytest.mark.parametrize(
    "allocator",
    [
        compute_inverse_vol_weights,
        compute_risk_parity_weights,
        compute_mvo_weights,
        compute_hrp_weights,
    ],
)
def test_future_price_rows_do_not_change_prior_weights(allocator, synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    decision_time = predictions["timestamp"].min()
    perturbed = prices.with_columns(
        pl.when(pl.col("timestamp") > decision_time)
        .then(pl.col("close") * (1 + pl.col("symbol").str.slice(1).cast(pl.Int64)))
        .otherwise(pl.col("close"))
        .alias("close")
    )

    def decision_weights(price_frame: pl.DataFrame) -> pl.DataFrame:
        return (
            allocator(predictions, price_frame, top_k=4)
            .filter(pl.col("timestamp") == decision_time)
            .sort("symbol")
        )

    baseline = decision_weights(prices)
    future_changed = decision_weights(perturbed)
    assert baseline["symbol"].to_list() == future_changed["symbol"].to_list()
    np.testing.assert_allclose(
        baseline["weight"].to_numpy(), future_changed["weight"].to_numpy(), atol=1e-12, rtol=0.0
    )


# -----------------------------------------------------------------------------
# compute_hrp_weights 检查
# -----------------------------------------------------------------------------


def test_hrp_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_hrp_weights(predictions, prices, top_k=4)
    _assert_output_shape(out)
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)
    _assert_top_k_selected(out, top_k=4)


def test_hrp_long_short_is_dollar_neutral(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_hrp_weights(predictions, prices, top_k=3, long_short=True)
    _assert_dollar_neutral(out, gross_target=2.0)


def test_hrp_falls_back_to_equal_weight_on_short_history() -> None:
    """历史不足 20 天时，HRP 无法估计协方差矩阵，应回退为等权。"""
    rng = np.random.default_rng(0)
    n_dates = 10  # 明显低于 20 个观测值的下限
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 1, 10), "1d", eager=True)
    price_rows = []
    for i, t in enumerate(ts):
        for j, s in enumerate(["A", "B", "C", "D"]):
            price_rows.append({"timestamp": t, "symbol": s, "close": 100.0 + float(rng.normal())})
    prices = pl.DataFrame(price_rows)
    predictions = pl.DataFrame(
        {
            "timestamp": [ts[-1]] * 4,
            "symbol": ["A", "B", "C", "D"],
            "y_score": [0.0, 1.0, 2.0, 3.0],
        }
    )
    out = compute_hrp_weights(predictions, prices, top_k=4)
    # 等权时每个标的权重为 1/4。
    for w in out["weight"].to_list():
        assert abs(w - 0.25) < 1e-9


def test_hrp_deterministic(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    a = compute_hrp_weights(predictions, prices, top_k=4)
    b = compute_hrp_weights(predictions, prices, top_k=4)
    assert a.sort("timestamp", "symbol").equals(b.sort("timestamp", "symbol"))


# -----------------------------------------------------------------------------
# compute_mvo_weights 检查
# -----------------------------------------------------------------------------


def test_mvo_long_only_contracts(synthetic_panel) -> None:
    predictions, prices = synthetic_panel
    out = compute_mvo_weights(predictions, prices, top_k=4, max_weight=0.5)
    _assert_output_shape(out)
    _assert_non_negative(out)
    # 若最优权重低于 1e-6，部分标的可能不会出现在输出中，因此不固定标的数量；
    # 但权重之和仍应约为 1。
    per_date = out.group_by("timestamp").agg(pl.col("weight").sum().alias("s"))
    for s in per_date["s"].to_list():
        assert abs(s - 1.0) < 1e-6


def test_mvo_long_short_gross_normalized_to_1_and_dollar_neutral(synthetic_panel) -> None:
    """MVO long/short 将 gross 归一化为 1，并使用 dollar-neutral 约束。"""
    predictions, prices = synthetic_panel
    out = compute_mvo_weights(predictions, prices, top_k=3, long_short=True, max_weight=0.5)
    _assert_dollar_neutral(out, gross_target=1.0)


def test_mvo_respects_position_cap(synthetic_panel) -> None:
    """纯多头路径完成归一化后，任何权重都不应超过 max_weight。"""
    predictions, prices = synthetic_panel
    out = compute_mvo_weights(predictions, prices, top_k=8, max_weight=0.15)
    # 为重新标准化和浮点误差保留较小容差。
    assert out["weight"].max() <= 0.15 + 5e-3


def test_mvo_falls_back_to_equal_weight_on_short_history() -> None:
    """历史上只有 20 个日期但 lookback=126 时，MVO 会回退为等权。"""
    rng = np.random.default_rng(0)
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 1, 20), "1d", eager=True)
    price_rows = []
    for t in ts:
        for s in ["A", "B", "C", "D"]:
            price_rows.append({"timestamp": t, "symbol": s, "close": 100.0 + float(rng.normal())})
    prices = pl.DataFrame(price_rows)
    predictions = pl.DataFrame(
        {
            "timestamp": [ts[-1]] * 4,
            "symbol": ["A", "B", "C", "D"],
            "y_score": [0.0, 1.0, 2.0, 3.0],
        }
    )
    out = compute_mvo_weights(predictions, prices, top_k=4)
    for w in out["weight"].to_list():
        assert abs(w - 0.25) < 1e-9


def _two_asset_panel(n_dates: int = 200) -> tuple[pl.DataFrame, pl.DataFrame]:
    """包含两个名称、具有完整收益窗口且每天都再平衡的横截面。"""
    rng = np.random.default_rng(0)
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 12, 31), "1d", eager=True)[:n_dates]
    price_rows = []
    for t in ts:
        for s in ["A", "B"]:
            price_rows.append({"timestamp": t, "symbol": s, "close": 100.0 + float(rng.normal())})
    prices = pl.DataFrame(price_rows)
    rebalances = ts[-20:]
    predictions = pl.DataFrame(
        {
            "timestamp": [t for t in rebalances for _ in range(2)],
            "symbol": ["A", "B"] * len(rebalances),
            "y_score": [float(rng.normal()) for _ in range(2 * len(rebalances))],
        }
    )
    return predictions, prices


def test_mvo_allocates_a_two_asset_cross_section() -> None:
    """`top_k=2` is a solvable mean-variance problem, not a rebalance to skip.

    Ledoit-Wolf shrinks a 2x2 covariance and the SLSQP solve is well posed on two bounded
    weights that sum to one. The allocator used to require three names and `continue` past
    every date with fewer, which for a long-only `top_k=2` sweep meant every date: the
    function returned an empty frame, the engine opened no position, and the run registered
    as a Sharpe of 0.0 over 2,063 periods.
    """
    predictions, prices = _two_asset_panel()
    out = compute_mvo_weights(predictions, prices, top_k=2, lookback=63)

    assert set(out.columns) == {"timestamp", "symbol", "weight"}
    rebalances = predictions["timestamp"].unique()
    assert out["timestamp"].n_unique() == rebalances.len(), (
        "every rebalance must carry a target weight; a skipped one is an unopened position"
    )
    _assert_long_only_sums_to_1(out)
    _assert_non_negative(out)


def test_mvo_emits_the_one_feasible_weight_for_a_single_name() -> None:
    """只选中一个名称时没有可优化的内容，但仍应持有该仓位。"""
    rng = np.random.default_rng(1)
    ts = pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 12, 31), "1d", eager=True)[:200]
    price_rows = [{"timestamp": t, "symbol": "A", "close": 100.0 + float(rng.normal())} for t in ts]
    prices = pl.DataFrame(price_rows)
    predictions = pl.DataFrame({"timestamp": [ts[-1]], "symbol": ["A"], "y_score": [1.0]})

    out = compute_mvo_weights(predictions, prices, top_k=2, lookback=63)

    assert out.height == 1
    assert abs(out["weight"][0] - 1.0) < 1e-9


# -----------------------------------------------------------------------------
# 输入兼容性：价格数据可包含 'close' 或 'ret' 列
# -----------------------------------------------------------------------------


def test_inverse_vol_accepts_ret_column_directly(synthetic_panel) -> None:
    """若价格数据已含 'ret'，分配器会直接使用它，而不是计算 pct_change('close')。"""
    predictions, prices = synthetic_panel
    ret_prices = (
        prices.sort("timestamp", "symbol")
        .with_columns(ret=pl.col("close").pct_change().over("symbol"))
        .select("timestamp", "symbol", "ret")
    )
    out = compute_inverse_vol_weights(predictions, ret_prices, top_k=4)
    _assert_long_only_sums_to_1(out)
    _assert_top_k_selected(out, top_k=4)


def test_long_short_top_k_is_capped_to_disjoint_sides() -> None:
    """19 个资产请求 long/short top-10 时，每侧必须得到 9 个互不重叠的名称。"""
    from case_studies.utils.signals import build_target_weights

    timestamp = datetime(2024, 1, 2)
    predictions = pl.DataFrame(
        {
            "timestamp": [timestamp] * 19,
            "symbol": [f"S{i:02d}" for i in range(19)],
            "y_score": [float(i + 1) for i in range(19)],
        }
    )
    weights = build_target_weights(
        predictions,
        method="score_weighted_top_k",
        top_k=10,
        long_short=True,
    )

    assert weights.height == 18
    assert weights.select(pl.struct("timestamp", "symbol").is_duplicated().any()).item() is False
    assert weights.filter(pl.col("weight") > 0).height == 9
    assert weights.filter(pl.col("weight") < 0).height == 9
    assert weights.filter(pl.col("symbol") == "S09").is_empty()


def test_a_cap_redistributes_in_equal_shares_and_drops_no_name() -> None:
    """``_cap_weights`` 为每个未触及上限的名称增加相同数量，而不是按比例分配。

    此行为的两个方面都曾被错误记录，并且错误说法在有人查看循环逻辑前已写进两本案例研究笔记本的说明中。docstring 曾写作
    "redistribute excess proportionally"；实际代码计算 ``excess / n_free``，并将该增量加到每个仍低于上限的名称上。
    此外，过去的说明还称上限会改变持仓名称，但实际上它不会筛除任何行：绑定上限改变的是同一持仓集合内部的相对敞口。

    fixture 的构造使两种规则产生明显不同的结果。三个未触及上限的名称分别持有 0.18、0.08 和 0.04；等额分配会为每个名称增加 +0.10，
    按比例分配则会分别增加 +0.18、+0.08 和 +0.04。若测试从相等的初始权重开始，两种规则都会通过，无法固定任何行为。
    """
    from case_studies.utils.allocation import _cap_weights

    df = pl.DataFrame(
        {
            "timestamp": ["2016-01-31"] * 4,
            "symbol": ["OVER", "BIG", "MID", "SMALL"],
            "weight": [0.70, 0.18, 0.08, 0.04],
        }
    )
    out = _cap_weights(df, max_weight=0.40)

    assert out.height == df.height, "a cap must drop no name"
    assert sorted(out["symbol"]) == sorted(df["symbol"]), "the holding set must not change"

    before = dict(zip(df["symbol"], df["weight"], strict=True))
    after = dict(zip(out["symbol"], out["weight"], strict=True))

    assert after["OVER"] == pytest.approx(0.40), "the over-cap name is clipped to the cap"
    bumps = [after[s] - before[s] for s in ("BIG", "MID", "SMALL")]
    assert bumps == pytest.approx([0.10, 0.10, 0.10]), (
        "each uncapped name takes an equal share of the 0.30 excess, not a proportional one"
    )
    assert sum(after.values()) == pytest.approx(sum(before.values())), "the cap conserves gross"
