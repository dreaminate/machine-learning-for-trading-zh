"""针对 case_studies/utils/backtest_runner.py 辅助函数的回归测试。

固定 roborev 任务 #2904、#2501、#2502、#2500 中的 P2.4 修复：
- ``_align_symbol_dtype`` 在 ticker 与 id 不匹配时提供案例研究上下文。
- ``substitute_continuous_return_for_classification`` 会在 continuous-return parquet 出现重复
  (timestamp, symbol) 行或 left-join 导致行数变化时抛出异常。
- ``apply_universe_filter`` 会先将日内级时间戳聚合到日期粒度，
  再计算日期内排名。
- ``_MAX_NULL_RATE`` 常量会传入 ``max_null_rate`` 参数。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import polars as pl
import pytest

from case_studies.utils.backtest_runner import (
    _MAX_NULL_RATE,
    _align_symbol_dtype,
    _target_weights_by_timestamp,
    apply_universe_filter,
    run_plumbing_test,
    substitute_continuous_return_for_classification,
)


def test_max_null_rate_constant_default() -> None:
    assert _MAX_NULL_RATE == 0.10


def test_vectorized_plumbing_test_runs_random_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import case_studies.utils.backtest_runner as br

    spec = {
        "version": 2,
        "strategy": {"rebalance": {"mode": "vectorized"}},
        "backtest_config": {},
    }
    predictions = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1), datetime(2024, 1, 1)],
            "symbol": ["A", "B"],
            "y_score": [0.8, 0.2],
            "y_true": [0.1, -0.1],
        }
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kwargs: args[2])

    def fake_run_backtest(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(metrics={"sharpe": 0.25})

    monkeypatch.setattr(br, "run_backtest", fake_run_backtest)

    observed = run_plumbing_test(
        "demo",
        pl.DataFrame(),
        spec,
        predictions=predictions,
        label="fwd_ret_1m",
        seed=7,
    )

    randomized = captured["predictions"]
    assert isinstance(randomized, pl.DataFrame)
    assert observed == 0.25
    assert captured["register"] is False
    assert randomized["y_true"].to_list() == predictions["y_true"].to_list()
    assert randomized["y_score"].to_list() != predictions["y_score"].to_list()


def test_vectorized_plumbing_test_resolves_primary_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.registry as registry

    spec = {
        "version": 2,
        "strategy": {"rebalance": {"mode": "vectorized"}},
        "backtest_config": {},
    }
    predictions = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1), datetime(2024, 1, 1)],
            "symbol": ["A", "B"],
            "y_score": [0.8, 0.2],
            "y_true": [0.1, -0.1],
        }
    )
    requested: dict[str, object] = {}
    backtest_call: dict[str, object] = {}

    monkeypatch.setattr(
        br,
        "get_backtest_config",
        lambda _: SimpleNamespace(primary_label="fwd_ret_1d"),
    )
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kwargs: args[2])

    def fake_index(case_study, *, label, split):
        requested.update(case_study=case_study, label=label, split=split)
        return pl.DataFrame({"prediction_hash": ["abc123"]})

    monkeypatch.setattr(registry, "load_prediction_index", fake_index)
    monkeypatch.setattr(registry, "read_predictions", lambda *_args: predictions)

    def fake_backtest(*args, **kwargs):
        backtest_call["prediction_hash"] = args[1]
        backtest_call.update(kwargs)
        return SimpleNamespace(metrics={"sharpe": 0.0})

    monkeypatch.setattr(br, "run_backtest", fake_backtest)

    observed = run_plumbing_test("demo", pl.DataFrame(), spec)

    assert observed == 0.0
    assert requested == {
        "case_study": "demo",
        "label": "fwd_ret_1d",
        "split": "validation",
    }
    assert backtest_call["prediction_hash"] == "abc123"
    assert backtest_call["register"] is False


def test_align_symbol_dtype_same_dtype_passthrough() -> None:
    target = pl.DataFrame({"symbol": ["A", "B"]})
    other = pl.DataFrame({"symbol": ["C", "D"]})
    out = _align_symbol_dtype(target, other, case_study="x", target_side="t", other_side="o")
    assert out.schema["symbol"] == pl.Utf8
    # dtype 相同时，返回的 frame 就是原始 frame。
    assert out.equals(other)


def test_align_symbol_dtype_int_target_numeric_string_source() -> None:
    target = pl.DataFrame({"symbol": [1, 2]}, schema={"symbol": pl.UInt32})
    other = pl.DataFrame({"symbol": ["10", "20"]})
    out = _align_symbol_dtype(
        target, other, case_study="us_firm", target_side="weights", other_side="prices"
    )
    assert out.schema["symbol"] == pl.UInt32
    assert out["symbol"].to_list() == [10, 20]


def test_align_symbol_dtype_int_target_ticker_source_raises_with_context() -> None:
    target = pl.DataFrame({"symbol": [1, 2]}, schema={"symbol": pl.UInt32})
    other = pl.DataFrame({"symbol": ["AAPL", "MSFT"]})
    with pytest.raises(TypeError, match=r"case_study='broken'"):
        _align_symbol_dtype(
            target,
            other,
            case_study="broken",
            target_side="weights",
            other_side="prices",
        )


def test_align_symbol_dtype_int_source_to_string_target() -> None:
    target = pl.DataFrame({"symbol": ["A"]})
    other = pl.DataFrame({"symbol": [1, 2]}, schema={"symbol": pl.UInt32})
    out = _align_symbol_dtype(target, other, case_study="x", target_side="t", other_side="o")
    assert out.schema["symbol"] == pl.Utf8


def test_target_weights_are_deterministic_across_input_order() -> None:
    timestamp = datetime(2024, 1, 2)
    weights = pl.DataFrame(
        {
            "timestamp": [timestamp, timestamp, timestamp],
            "symbol": ["C", "A", "B"],
            "weight": [0.2, 0.5, 0.3],
        }
    )

    expected = {timestamp: {"A": 0.5, "B": 0.3, "C": 0.2}}
    assert _target_weights_by_timestamp(weights) == expected
    assert _target_weights_by_timestamp(weights.reverse()) == expected


def test_target_weights_reject_duplicate_keys() -> None:
    timestamp = datetime(2024, 1, 2)
    weights = pl.DataFrame(
        {
            "timestamp": [timestamp, timestamp],
            "symbol": ["A", "A"],
            "weight": [0.5, -0.5],
        }
    )
    with pytest.raises(ValueError, match="duplicate timestamp-symbol"):
        _target_weights_by_timestamp(weights)


def test_precompute_weights_forwards_prediction_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    import case_studies.utils.backtest_runner as br

    timestamp = datetime(2024, 1, 2)
    predictions = pl.DataFrame({"timestamp": [timestamp], "symbol": ["BTC"], "y_score": [0.1]})
    base_weights = pl.DataFrame({"timestamp": [timestamp], "symbol": ["BTC"], "weight": [1.0]})
    captured = {}

    monkeypatch.setattr(br, "build_target_weights_from_config", lambda *_args: base_weights)

    def fake_apply(*_args, **kwargs):
        captured.update(kwargs)
        return base_weights

    monkeypatch.setattr(br, "_apply_allocation", fake_apply)
    result = br.precompute_weights(
        predictions,
        {
            "signal": {"method": "equal_weight_top_k"},
            "allocation": {"method": "conformal_weighted"},
        },
        pl.DataFrame(),
        label="fwd_ret_24h",
        case_study="crypto_perps_funding",
        prediction_hash="current_mae_pit",
    )

    assert result.equals(base_weights)
    assert captured["prediction_hash"] == "current_mae_pit"


def test_apply_universe_filter_collapses_intraday_to_date_grain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多个日内 bar 可以属于同一日期，但排名应按日期计算，而不是按每根 bar 计算。

    如果不先按日期聚合，同一 (date, symbol) 下的两个日内 bar 会使日排名的分母变成 2N 而非 N，
    从而在不显眼的情况下按单根 bar 的样本范围进行筛选。
    """
    cs = "sp500_options_test"
    cs_dir = tmp_path / cs / "config"
    cs_dir.mkdir(parents=True)
    (cs_dir / "setup.yaml").write_text(
        dedent(
            """
            backtest:
              sweep:
                htm_cost_cascade:
                  liquid_quantile: 0.50
            """
        ).strip()
    )
    import case_studies.utils.backtest_runner as br

    monkeypatch.setattr(br, "CASE_STUDIES_DIR", str(tmp_path), raising=False)
    # ``CASE_STUDIES_DIR`` 在函数内部延迟导入，因此也要修改源模块 ``utils``，
    # 这样重新绑定才会生效。
    import utils as _utils  # type: ignore

    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", str(tmp_path), raising=False)

    # 每个 (date, symbol) 有两个日内 bar。若不按日期聚合，排名
    # 分母会是 4（两个 bar × 两个 symbol），两只 symbol 都会
    # 落在 0.50 分位；按日期聚合后，分母为 2（两个
    # symbol），价差更小的 symbol（A）会成为唯一保留项。
    d1 = datetime(2024, 1, 2)
    bar_open = datetime(2024, 1, 2, 9, 30)
    bar_close = datetime(2024, 1, 2, 16, 0)
    prices = pl.DataFrame(
        {
            "timestamp": [bar_open, bar_close, bar_open, bar_close],
            "symbol": ["A", "A", "B", "B"],
            "instr_rel_spread": [0.01, 0.012, 0.05, 0.06],
        }
    )
    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d1],
            "symbol": ["A", "B"],
        }
    )
    out = apply_universe_filter(
        predictions, prices, case_study=cs, signal_config={"universe_filter": "liquid"}
    )
    # 只有价差更小的 symbol（A）能通过 0.50 分位筛选。
    assert out["symbol"].to_list() == ["A"]


def test_substitute_continuous_return_dedupe_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cs = "test_cs"
    cs_dir = tmp_path / cs
    (cs_dir / "config").mkdir(parents=True)
    (cs_dir / "labels").mkdir()
    (cs_dir / "config" / "setup.yaml").write_text(
        dedent(
            """
            labels:
              classification_eval_label:
                fwd_dir_1d: fwd_ret_1d
            """
        ).strip()
    )
    # continuous-return parquet 中有一行重复的 (timestamp, symbol)。
    d1 = datetime(2024, 1, 2)
    eval_df = pl.DataFrame(
        {
            "timestamp": [d1, d1, d1],  # (d1, "A") 出现 2×——重复！
            "symbol": ["A", "A", "B"],
            "fwd_ret_1d": [0.01, 0.02, 0.03],
        }
    )
    eval_df.write_parquet(cs_dir / "labels" / "fwd_ret_1d.parquet")

    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d1],
            "symbol": ["A", "B"],
            "y_score": [0.1, 0.2],
            "y_true": [1, 0],
        }
    )

    import case_studies.utils.backtest_runner as br
    import utils as _utils  # type: ignore

    # 这里必须是 Path，而非 str：`get_case_study_dir` 会用 `/` 与其拼接，
    # 标签产物现在通过这种方式解析，因此输出隔离也能作用于它。
    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    # `CASE_STUDIES_DIR` 只用于读取 `setup.yaml`。标签 parquet 属于生成产物，
    # 因此函数通过 `get_case_study_dir` 解析它；该函数会先读取 `ML4T_OUTPUT_DIR`，
    # 然后才会查看 `CASE_STUDIES_DIR`——参见导入 `backtest_runner.py` 的 `_case_dir` 时的注释。
    # 如果只修改模块常量，一旦设置了该变量，两次读取就会指向不同目录；
    # `tests/conftest.py` 的会话级输出 fixture 会在任一测试首次请求时设置它，并在本次运行剩余时间内生效。
    # 这就是该测试单独运行时通过、在整个测试集里却失败的原因。
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    with pytest.raises(ValueError, match=r"duplicate \(timestamp, symbol\)"):
        substitute_continuous_return_for_classification(
            predictions, case_study=cs, label="fwd_dir_1d"
        )


def test_substitute_continuous_return_max_null_rate_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """传入 ``max_null_rate=1.0`` 后，处于合理高空值率场景的调用方也可以继续处理。"""
    cs = "test_cs_nulls"
    cs_dir = tmp_path / cs
    (cs_dir / "config").mkdir(parents=True)
    (cs_dir / "labels").mkdir()
    (cs_dir / "config" / "setup.yaml").write_text(
        dedent(
            """
            labels:
              classification_eval_label:
                fwd_dir_1d: fwd_ret_1d
            """
        ).strip()
    )
    d1 = datetime(2024, 1, 2)
    d2 = datetime(2024, 1, 3)
    # Eval parquet 只覆盖 d1，不覆盖 d2——d2 上的预测会匹配到空值。
    eval_df = pl.DataFrame({"timestamp": [d1], "symbol": ["A"], "fwd_ret_1d": [0.01]})
    eval_df.write_parquet(cs_dir / "labels" / "fwd_ret_1d.parquet")

    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d2, d2, d2],
            "symbol": ["A", "A", "B", "C"],
            "y_score": [0.1, 0.2, 0.3, 0.4],
            "y_true": [1, 0, 1, 0],
        }
    )

    import case_studies.utils.backtest_runner as br
    import utils as _utils  # type: ignore

    # 这里必须是 Path，而非 str：`get_case_study_dir` 会用 `/` 与其拼接，
    # 标签产物现在通过这种方式解析，因此输出隔离也能作用于它。
    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", Path(tmp_path), raising=False)
    # `CASE_STUDIES_DIR` 只用于读取 `setup.yaml`。标签 parquet 属于生成产物，
    # 因此函数通过 `get_case_study_dir` 解析它；该函数会先读取 `ML4T_OUTPUT_DIR`，
    # 然后才会查看 `CASE_STUDIES_DIR`——参见导入 `backtest_runner.py` 的 `_case_dir` 时的注释。
    # 如果只修改模块常量，一旦设置了该变量，两次读取就会指向不同目录；
    # `tests/conftest.py` 的会话级输出 fixture 会在任一测试首次请求时设置它，并在本次运行剩余时间内生效。
    # 这就是该测试单独运行时通过、在整个测试集里却失败的原因。
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    # 默认上限（10%）会触发异常：3/4 = 75% 的空值率。
    with pytest.raises(ValueError, match=r"exceeds max_null_rate"):
        substitute_continuous_return_for_classification(
            predictions, case_study=cs, label="fwd_dir_1d"
        )
    # 覆盖参数会放宽上限；缺失行会被丢弃，而不是触发异常。
    out = substitute_continuous_return_for_classification(
        predictions, case_study=cs, label="fwd_dir_1d", max_null_rate=1.0
    )
    assert out.height == 1
    assert out["y_true"].to_list() == [0.01]


def test_the_continuous_return_label_is_read_from_the_isolated_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """标签 parquet 是生成产物，因此由 ML4T_OUTPUT_DIR 决定读取位置。

    配置仍保留在 checkout 中，因为它属于源码；只有产物会移动。产物与源码放在一起时，
    两个目录相同，因此生产环境中读取 checkout 从来不会出错，而隔离运行时总会出错。CI 中在
    `crypto_perps_funding` 13_backtest 上测得：它为同一次运行刚写入的标签抛出了 FileNotFoundError。
    """
    cs = "isolated_cs"
    source = tmp_path / "checkout"
    (source / cs / "config").mkdir(parents=True)
    (source / cs / "config" / "setup.yaml").write_text(
        dedent(
            """
            labels:
              classification_eval_label:
                fwd_dir_1d: fwd_ret_1d
            """
        ).strip()
    )
    # checkout 中刻意不放 labels/：唯一副本位于输出根目录。
    output = tmp_path / "output"
    (output / cs / "labels").mkdir(parents=True)
    d1 = datetime(2024, 1, 2)
    pl.DataFrame(
        {"timestamp": [d1, d1], "symbol": ["A", "B"], "fwd_ret_1d": [0.011, 0.031]}
    ).write_parquet(output / cs / "labels" / "fwd_ret_1d.parquet")

    predictions = pl.DataFrame(
        {
            "timestamp": [d1, d1],
            "symbol": ["A", "B"],
            "y_score": [0.1, 0.2],
            "y_true": [1, 0],
        }
    )

    import case_studies.utils.backtest_runner as br
    import utils as _utils  # type: ignore

    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", source, raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", source, raising=False)
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(output))

    out = substitute_continuous_return_for_classification(
        predictions, case_study=cs, label="fwd_dir_1d"
    )

    assert out["y_true"].to_list() == [0.011, 0.031]


class TestAnAllocationThatProducedNoTargetIsRefused:
    """A run with no target weight at any rebalance is an absence, not a Sharpe of 0.0.

    `_refuse_an_allocation_that_produced_no_target` runs immediately before
    `register_backtest_run`, so the row never reaches the registry. It matters because nothing
    downstream filters it out of the trial count: `cohort_metrics` lists cohort members straight
    from `backtest_runs` with no zero-trade clause, so an absence is counted as a trial against
    every real candidate beside it.
    """

    @staticmethod
    def _returns(n: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": [datetime(2023, 1, 1) + timedelta(days=i) for i in range(n)],
                "daily_return": [0.0] * n,
            }
        )

    @staticmethod
    def _weights(n: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": [datetime(2023, 1, 1) + timedelta(days=i) for i in range(n)],
                "symbol": ["EUR_USD"] * n,
                "weight": [1.0] * n,
            },
            schema={"timestamp": pl.Datetime, "symbol": pl.String, "weight": pl.Float64},
        )

    SPEC = {
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 2},
            "allocation": {"method": "mvo_ledoit_wolf", "lookback": 63},
            "rebalance": {"cadence": "daily_ny_close", "min_weight_change": 0.005},
        }
    }

    def test_an_empty_weight_frame_over_a_real_window_raises(self) -> None:
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        with pytest.raises(ValueError, match="no target weight at any rebalance"):
            _refuse_an_allocation_that_produced_no_target(
                self._weights(0), self._returns(2063), self.SPEC
            )

    def test_a_run_with_targets_passes(self) -> None:
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        _refuse_an_allocation_that_produced_no_target(
            self._weights(2063), self._returns(2063), self.SPEC
        )

    def test_a_short_fixture_panel_that_books_no_order_passes(self) -> None:
        # 一个 bar 的 CI fixture 有目标，但在 `next_bar` 执行模式下没有后续 bar 可用于成交，
        # 因此它合法地记录零个订单。该守卫的早期版本检查了
        # `num_trades == 0`，并阻止了 `test_research_contract_execution` 和
        # `test_cme_futures_research` 中十一项这样的 fixture 回测。
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        _refuse_an_allocation_that_produced_no_target(self._weights(1), self._returns(1), self.SPEC)

    def test_an_empty_return_series_is_left_to_its_own_diagnosis(self) -> None:
        from case_studies.utils.backtest_runner import (
            _refuse_an_allocation_that_produced_no_target,
        )

        _refuse_an_allocation_that_produced_no_target(self._weights(0), self._returns(0), {})


def _vectorized_with_missing_outcome(missing_weight: float) -> dict:
    """一个调仓日内选中了两个标的，其中一个没有未来收益。"""
    from case_studies.utils.backtest_runner import _run_vectorized

    dates = [datetime(2024, 1, i) for i in (2, 3, 4)]
    weights = pl.DataFrame(
        {
            "timestamp": dates * 2,
            "symbol": ["AAA"] * 3 + ["BBB"] * 3,
            "weight": [0.5, 0.5, 0.5] + [missing_weight, 0.5, 0.5],
        }
    )
    # BBB 在第一个日期没有结果行，因此引擎无法为该持仓定价。
    outcomes = pl.DataFrame(
        {
            "timestamp": dates + dates[1:],
            "symbol": ["AAA"] * 3 + ["BBB"] * 2,
            "y_true": [0.01, 0.02, -0.01, 0.03, 0.0],
        }
    ).with_columns(y_pred=pl.col("y_true"))
    return _run_vectorized(
        weights=weights,
        predictions=outcomes,
        prices=pl.DataFrame(
            {"timestamp": dates * 2, "symbol": ["AAA"] * 3 + ["BBB"] * 3, "close": 100.0}
        ),
        cost_spec={"model": "percentage", "commission_bps": 0.0, "slippage_bps": 0.0},
        cadence="daily",
        label="fwd_ret_1d",
        case_study="us_firm_characteristics",
        initial_cash=1e6,
        prediction_hash=None,
        rebalance_step=1,
    )


def test_a_selected_position_with_no_outcome_row_stops_the_run() -> None:
    """inner-join 将该持仓标记为收益恰好为零，但它仍产生了换手成本。

    这证明存在一个无人能够定价的持仓，而不是应当排除该持仓；`n_positions` 却把减少后的数量当作预期结果报告出来。
    """
    with pytest.raises(ValueError, match="no usable outcome"):
        _vectorized_with_missing_outcome(0.5)


def test_a_zero_weight_needs_no_outcome() -> None:
    """权重为零就不构成持仓：其结果不会影响这里的任何数值。"""
    out = _vectorized_with_missing_outcome(0.0)
    assert out["daily_returns"].height == 3


# 以下两个标签值来自 ~/Dropbox/ml4t/case-studies/us_firm_characteristics/labels/fwd_ret_1m.parquet，所有 us_firm_characteristics 回测都从该面板读取 `y_true`。
# 其中最大的一个月前向收益为 +18.9975（stock_id 2001992，1993-08-31），最小为 -0.960633。
# 高于 +100% 和 +500% 的收益分别有 1,723 条和 20 条，排名前五的空头一旦选中这类股票，就会遇到相应的大幅上涨。
_PANEL_MAX_FWD_RET_1M = 18.9975
_PANEL_MIN_FWD_RET_1M = -0.960633


def _vectorized_long_short(short_weight: float, short_outcome: float) -> dict:
    """在三个再平衡日期使用一只多头和一只空头，收益取自真实面板。"""
    from case_studies.utils.backtest_runner import _run_vectorized

    dates = [datetime(2024, 1, i) for i in (2, 3, 4)]
    weights = pl.DataFrame(
        {
            "timestamp": dates * 2,
            "symbol": ["AAA"] * 3 + ["BBB"] * 3,
            "weight": [0.5, 0.5, 0.5] + [short_weight, short_weight, short_weight],
        }
    )
    outcomes = pl.DataFrame(
        {
            "timestamp": dates * 2,
            "symbol": ["AAA"] * 3 + ["BBB"] * 3,
            "y_true": [0.01, 0.02, -0.01] + [short_outcome, 0.0, 0.0],
        }
    ).with_columns(y_pred=pl.col("y_true"))
    return _run_vectorized(
        weights=weights,
        predictions=outcomes,
        prices=pl.DataFrame(
            {"timestamp": dates * 2, "symbol": ["AAA"] * 3 + ["BBB"] * 3, "close": 100.0}
        ),
        cost_spec={"model": "percentage", "commission_bps": 0.0, "slippage_bps": 0.0},
        cadence="daily",
        label="fwd_ret_1m",
        case_study="us_firm_characteristics",
        initial_cash=1e6,
        prediction_hash=None,
        rebalance_step=1,
    )


def test_a_short_whose_outcome_exceeds_its_own_notional_stops_the_run() -> None:
    """单期收益低于 -100% 时应拒绝运行。此前这种结果曾被登记为有效回测。

    ``gross_ret = sum(weight * y_true)`` 不模拟经纪商，持有期内空头亏损没有上限。us_firm_characteristics 登记的 2,620 次回测中，46 次出现低于 -100% 的月份，最差为 -168.9%。这些回测使用的账户配置禁止杠杆，并设置了本应触发平仓的空头维持保证金。
    """
    with pytest.raises(ValueError, match="lose more than the whole account"):
        _vectorized_long_short(short_weight=-0.5, short_outcome=_PANEL_MAX_FWD_RET_1M)


def test_a_long_book_at_the_panels_worst_outcome_is_bounded_and_runs() -> None:
    """在此面板的最差收益下，全额投资的多头组合也达不到 -100% 的亏损，不应被拦截。

    两只标的都按 0.5 权重做多，即使同时取面板最差前向收益，组合单期损失也只有约 96.1%，是持仓可以实现的损失。
    """
    out = _vectorized_long_short(short_weight=0.5, short_outcome=_PANEL_MIN_FWD_RET_1M)
    assert out["daily_returns"].height == 3
    worst = out["daily_returns"]["daily_return"].min()
    assert -1.0 < worst < -0.4, worst
