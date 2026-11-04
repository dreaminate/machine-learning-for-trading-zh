from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices,
)
from utils.modeling import load_modeling_dataset


def test_crypto_modeling_splits_use_label_clock_before_feature_join(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import utils.modeling as modeling

    case_dir = tmp_path / "crypto_perps_funding"
    (case_dir / "config").mkdir(parents=True)
    (case_dir / "features").mkdir()
    (case_dir / "labels").mkdir()
    (case_dir / "config" / "setup.yaml").write_text(
        "labels:\n  primary: fwd_ret_8h\n  buffer: 8H\n"
    )

    full_ts = pl.datetime_range(datetime(2020, 1, 1), datetime(2021, 1, 3), "1d", eager=True)
    warm_ts = full_ts.filter(full_ts >= datetime(2021, 1, 1))
    pl.DataFrame(
        {
            "timestamp": full_ts,
            "symbol": ["AAA"] * len(full_ts),
            "fwd_ret_8h": [0.1] * len(full_ts),
        }
    ).write_parquet(case_dir / "labels" / "fwd_ret_8h.parquet")
    pl.DataFrame(
        {"timestamp": warm_ts, "symbol": ["AAA"] * len(warm_ts), "feature": [1.0] * len(warm_ts)}
    ).write_parquet(case_dir / "features" / "financial.parquet")

    captured = {}

    def capture_splits(frame, **_kwargs):
        captured["minimum"] = frame["timestamp"].min()
        return [{"fold": 0, "val_start": full_ts[0], "val_end": full_ts[-1]}]

    monkeypatch.setattr(modeling, "get_case_study_dir", lambda _case_id: case_dir)
    monkeypatch.setattr(modeling, "load_feature_spec", lambda *_args: {})
    monkeypatch.setattr(modeling, "load_label_spec", lambda *_args: {})
    monkeypatch.setattr(
        modeling,
        "resolve_storage_path",
        lambda _case_id, _spec, fallback: case_dir / fallback,
    )
    monkeypatch.setattr(modeling, "resolve_label_buffer", lambda *_args: "8H")
    monkeypatch.setattr(modeling, "generate_cv_splits", capture_splits)
    monkeypatch.setattr(modeling, "make_wf_config", lambda *_args, **_kwargs: None)

    result = modeling.load_modeling_dataset("crypto_perps_funding", "fwd_ret_8h")

    assert result.dataset["timestamp"].min() == datetime(2021, 1, 1)
    assert captured["minimum"] == datetime(2020, 1, 1)


def test_us_equities_pilot_helpers_preserve_current_outputs(seeded_output_dir) -> None:
    """试点辅助函数仍会返回案例研究声明的内容。

    ``seeded_output_dir`` 是必需项，并非无关设置。该 fixture 会将
    ml4t/third-edition-test-data 的 ``intermediates/<case study>/`` 复制到
    ``get_case_study_dir`` 解析出的目录中。没有它，加载器会在源码树中查找，
    发现那里没有 ``features/`` 或 ``labels/``，然后报错。这就是此前误以为这两个测试在等待工作站重建，导致它们一直被 ``test-unit-data`` 任务排除，直至 2026-09-10。
    """
    bt = get_backtest_config("us_equities_panel")
    prices = load_backtest_prices("us_equities_panel", max_symbols=2)
    mds = load_modeling_dataset("us_equities_panel", "fwd_ret_1d", max_symbols=2)

    assert bt.primary_label == "fwd_ret_1d"
    assert bt.label_buffer == "1D"
    assert bt.calendar == "NYSE"
    assert bt.cadence == "daily_close"

    assert prices.columns == ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
    assert prices["symbol"].n_unique() == 2

    assert mds.label_col == "fwd_ret_1d"
    assert mds.date_col == "timestamp"
    assert mds.entity_cols == ["symbol"]
    assert mds.join_cols == ["symbol", "timestamp"]
    # 62 个财务特征 + 9 个时间特征。`03_financial_features` 删除了 `size_rank`，因为它与
    # `liq_rank` 逐位完全相同；磁盘上的两个产物都采用了新的计数。
    assert len(mds.feature_names) == 71
    assert len(mds.splits) == 16
    assert mds.label_buffer == "1D"
    assert mds.task_type == "regression"


def test_microstructure_pilot_helpers_preserve_current_outputs(seeded_output_dir) -> None:
    """试点辅助函数仍会返回案例研究声明的内容。

    ``seeded_output_dir`` 是必需项，并非无关设置。该 fixture 会将
    ml4t/third-edition-test-data 的 ``intermediates/<case study>/`` 复制到
    ``get_case_study_dir`` 解析出的目录中。没有它，加载器会在源码树中查找，
    发现那里没有 ``features/`` 或 ``labels/``，然后报错。这就是此前误以为这两个测试在等待工作站重建，导致它们一直被 ``test-unit-data`` 任务排除，直至 2026-09-10。
    """
    bt = get_backtest_config("nasdaq100_microstructure")
    prices = load_backtest_prices("nasdaq100_microstructure", max_symbols=2)
    mds = load_modeling_dataset("nasdaq100_microstructure", "fwd_ret_15m", max_symbols=2)

    assert bt.primary_label == "fwd_ret_15m"
    # 16min，而非 15。purge 长度等于 horizon 加一根 bar，因为标签的退出端会读取
    # 比名称所示 horizon 多一根 bar 的报价，所以 15-minute buffer 会使每个训练窗口的
    # 最后一根 bar 落入第一个验证标签窗口。#737 将该值设为声明值，
    # 但这条断言没有随之更新。
    #
    # 此问题未被报告，因为 `test-unit-data` 按 node id 排除了该测试，
    # 理由是它需要 stage 01-05 产物，而 nasdaq 重建流程尚未生成这些产物。
    # 这对这条断言从来不成立：它只读取仓库配置，不读取数据；
    # 而且该排除自 2026-09-10 起已取消：fixture 一直都包含这些产物，
    # 测试也未请求这些产物。参见上方 docstring。
    assert bt.label_buffer == "16min"
    assert bt.calendar == "NYSE"
    assert bt.cadence == "15_minute"

    # 微观结构数据包含 OHLCV + bid/ask OHLC，使回测引擎可以
    # 对考虑价差的成交进行成本计量。
    required_cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
    assert all(c in prices.columns for c in required_cols)
    assert "bid_close" in prices.columns and "ask_close" in prices.columns
    assert prices["symbol"].n_unique() == 2

    assert mds.label_col == "fwd_ret_15m"
    assert mds.date_col == "timestamp"
    assert mds.entity_cols == ["symbol"]
    assert mds.join_cols == ["symbol", "timestamp"]
    assert len(mds.feature_names) == 88
    assert len(mds.splits) == 2
    assert mds.label_buffer == "16min"  # 使用相同的 buffer，理由相同。
    assert mds.task_type == "regression"


def test_universe_reduction_breaks_row_count_ties_on_entity_name() -> None:
    """行数相同时，每次调用都必须缩减到同一组样本。

    ``max_symbols`` 会选择行数最多的实体。在截断位置出现行数并列时，不稳定排序可能导致两个调用方将同一数据集缩减到相同大小，却选出不同的 symbol；例如，一个是缩减后的 stage-04 运行，另一个是其下游缩减后的模型笔记本。只有其中一方选中的 symbol 会带有空值的模型特征，流程虽能顺利完成，结果却是错误的。

    该面板中每个 symbol 的行数都相同，因此截断结果完全由平局时的排序规则决定；随后再对 frame 重新排序，以证明缩减结果不依赖 frame 顺序。
    """
    import polars as pl

    from utils.modeling import reduce_to_top_entities

    dataset = pl.DataFrame(
        {
            "symbol": [s for s in ("DELTA", "ALPHA", "CHARLIE", "BRAVO") for _ in range(3)],
            "value": list(range(12)),
        }
    )

    def kept(frame: pl.DataFrame) -> list[str]:
        return sorted(reduce_to_top_entities(frame, "symbol", 2)["symbol"].unique())

    assert kept(dataset) == ["ALPHA", "BRAVO"]
    assert kept(dataset.sort("value", descending=True)) == ["ALPHA", "BRAVO"]
    assert kept(dataset.sample(fraction=1.0, shuffle=True, seed=7)) == ["ALPHA", "BRAVO"]


def test_universe_reduction_prefers_history_over_name() -> None:
    """名称只用于打破平局，不是筛选标准：行数更多仍优先。"""
    import polars as pl

    from utils.modeling import reduce_to_top_entities

    dataset = pl.DataFrame(
        {"symbol": ["ZULU"] * 5 + ["ALPHA"] * 2 + ["BRAVO"] * 2, "value": list(range(9))}
    )
    assert sorted(reduce_to_top_entities(dataset, "symbol", 2)["symbol"].unique()) == [
        "ALPHA",
        "ZULU",
    ]
