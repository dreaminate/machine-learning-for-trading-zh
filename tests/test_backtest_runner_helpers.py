"""测试 ``case_studies/utils/backtest_runner.py`` 辅助函数的回归行为。

本文件固定 roborev 任务 #2904、#2501、#2502、#2500 中的 P2.4 修正：
- ticker 与数值 ID 类型不匹配时，``_align_symbol_dtype`` 应提供案例上下文；
- 连续收益 parquet 存在重复 ``(timestamp, symbol)`` 行，或左连接改变行数时，
  ``substitute_continuous_return_for_classification`` 应抛出异常；
- ``apply_universe_filter`` 计算逐日横截面排名前，先把日内时间戳折叠到日期粒度；
- ``_MAX_NULL_RATE`` 常量通过 ``max_null_rate`` 参数生效。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from textwrap import dedent

import polars as pl
import pytest

from case_studies.utils.backtest_runner import (
    _MAX_NULL_RATE,
    _align_symbol_dtype,
    apply_universe_filter,
    substitute_continuous_return_for_classification,
)


def test_max_null_rate_constant_default() -> None:
    assert _MAX_NULL_RATE == 0.10


def test_align_symbol_dtype_same_dtype_passthrough() -> None:
    target = pl.DataFrame({"symbol": ["A", "B"]})
    other = pl.DataFrame({"symbol": ["C", "D"]})
    out = _align_symbol_dtype(target, other, case_study="x", target_side="t", other_side="o")
    assert out.schema["symbol"] == pl.Utf8
    # dtype 一致时原样返回输入表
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


def test_apply_universe_filter_collapses_intraday_to_date_grain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同一日期的日内 bar 应参与逐日排名，而不是逐 bar 排名。

    如果不先按日期折叠，每个 ``(date, symbol)`` 的两根日内 bar 会使逐日排名分母从
    N 错误变为 2N，并静默改成在逐 bar 标的池内筛选。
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
    # 函数内部延迟导入 ``CASE_STUDIES_DIR``，因此还需修改来源模块 ``utils``，
    # 确保重新绑定生效。
    import utils as _utils  # type: ignore

    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", str(tmp_path), raising=False)

    # 每个 (date, symbol) 有两根日内 bar。不按日期折叠时，排名分母为 4（两根 bar ×
    # 两个标的），两个标的都会落在 0.50 分位；折叠后分母为 2，只有价差更窄的
    # 标的 A 入选。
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
    # 经过 0.50 分位筛选后，只保留价差更窄的标的 A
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
    # 连续收益 parquet 含重复的 (timestamp, symbol) 行
    d1 = datetime(2024, 1, 2)
    eval_df = pl.DataFrame(
        {
            "timestamp": [d1, d1, d1],  # (d1, "A") 出现两次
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

    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", str(tmp_path), raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", str(tmp_path), raising=False)

    with pytest.raises(ValueError, match=r"duplicate \(timestamp, symbol\)"):
        substitute_continuous_return_for_classification(
            predictions, case_study=cs, label="fwd_dir_1d"
        )


def test_substitute_continuous_return_max_null_rate_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """合法的高缺失率场景可传入 ``max_null_rate=1.0`` 放宽限制。"""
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
    # 评估 parquet 只覆盖 d1，不覆盖 d2，因此 d2 的预测连接结果为 null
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

    monkeypatch.setattr(_utils, "CASE_STUDIES_DIR", str(tmp_path), raising=False)
    monkeypatch.setattr(br, "CASE_STUDIES_DIR", str(tmp_path), raising=False)

    # 默认上限为 10%；此处缺失率为 3/4=75%，应触发异常
    with pytest.raises(ValueError, match=r"exceeds max_null_rate"):
        substitute_continuous_return_for_classification(
            predictions, case_study=cs, label="fwd_dir_1d"
        )
    # 参数覆盖放宽上限后，缺失行被删除，不再触发异常
    out = substitute_continuous_return_for_classification(
        predictions, case_study=cs, label="fwd_dir_1d", max_null_rate=1.0
    )
    assert out.height == 1
    assert out["y_true"].to_list() == [0.01]
