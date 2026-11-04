"""缩减交易总体不得改变各折在时间轴上的位置。

``load_modeling_dataset`` 会根据标签数据帧推导滚动前推几何结构，``generate_cv_splits`` 则读取传入数据帧中的唯一时间戳。#780 将 ``max_symbols`` 缩减操作移入扫描流程后，传入的数据帧也被缩减，因此预览运行的日历与其应当作为子集对应的 canonical 运行不同。

下游流程没有同步这一偏移。``canonical_window`` 始终会读取完整标签 parquet，因此 ``load_backtest_prices_for`` 按 canonical 几何结构截取价格，而预览预测却包含该范围之外的交易时段；随后 ``Strategy._decision_weights`` 会以 "decision artifact contains keys outside the backtest price grid" 为由拒绝该决策制品。2026-09-06 对 cme_futures 的测量显示：包含 30 个产品的完整总体，其第 0 折验证窗口为 2019-01-03..2020-01-02；5 产品预览运行的窗口为 2018-12-31..2019-12-30；`cs-cme_futures` 在 `13_backtest` 阶段因这两个窗口之间的两个交易时段而失败。

此处构造缩减样本时，被移除的实体包含其他保留实体所没有的日期，这正是两条时间线出现差异的原因。``top_entities`` 会保留行数最多的实体，因此历史较短的实体会被移除，而它恰好包含日历末尾的日期。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml

CASE = "reduction_geometry_cs"


def _seed(tmp_path: Path) -> None:
    case_dir = tmp_path / CASE
    (case_dir / "config").mkdir(parents=True)
    (case_dir / "features").mkdir()
    (case_dir / "labels").mkdir()
    (case_dir / "config" / "setup.yaml").write_text(
        yaml.safe_dump(
            {
                "strategy_id": CASE,
                "labels": {"primary": "fwd_ret_1d", "buffer": "1D"},
                "evaluation": {
                    "n_splits": 2,
                    "train_size": "1Y",
                    "val_size": "6M",
                    "calendar": "NYSE",
                    "periods_per_year": 252,
                },
            }
        )
    )

    long_days = pl.date_range(date(2018, 1, 1), date(2021, 6, 30), interval="1d", eager=True)
    tail_days = pl.date_range(date(2021, 7, 1), date(2021, 12, 31), interval="1d", eager=True)

    rows: dict[str, list] = {"timestamp": [], "symbol": []}
    # 四个历史较长、会被保留的实体；记录在 2021 年年中截止。
    for symbol in ("AAA", "BBB", "CCC", "DDD"):
        rows["timestamp"].extend(long_days.to_list())
        rows["symbol"].extend([symbol] * len(long_days))
    # 一个历史较短、会被移除的实体；它包含最后六个月的数据。
    rows["timestamp"].extend(tail_days.to_list())
    rows["symbol"].extend(["ZZZ"] * len(tail_days))

    frame = pl.DataFrame(rows)
    frame.with_columns(pl.lit(0.01).alias("fwd_ret_1d")).write_parquet(
        case_dir / "labels" / "fwd_ret_1d.parquet"
    )
    frame.with_columns(pl.lit(1.0).alias("feature")).write_parquet(
        case_dir / "features" / "financial.parquet"
    )


@pytest.fixture
def seeded_case_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    _seed(tmp_path)

    import utils.modeling as modeling
    from case_studies.utils import cv_window

    monkeypatch.setattr(modeling, "load_feature_spec", lambda *_args: {})
    monkeypatch.setattr(modeling, "load_label_spec", lambda *_args: {})
    monkeypatch.setattr(
        modeling,
        "resolve_storage_path",
        lambda _case_id, _spec, fallback: tmp_path / CASE / fallback,
    )
    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    yield tmp_path
    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()


def _windows(splits: list[dict]) -> list[tuple]:
    return [(s["fold"], s["val_start"], s["val_end"]) for s in splits]


def test_the_dropped_entity_really_does_shorten_the_timeline(seeded_case_study: Path) -> None:
    """若无此项检查，下方测试可能会在缩减对夹具毫无影响时照样通过。"""
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    reduced = load_modeling_dataset(CASE, "fwd_ret_1d", max_symbols=4)

    entity = full.entity_cols[0]
    assert full.dataset[entity].n_unique() == 5
    assert reduced.dataset[entity].n_unique() == 4
    assert reduced.dataset["timestamp"].max() < full.dataset["timestamp"].max()


def test_a_reduced_load_keeps_the_full_universe_fold_geometry(seeded_case_study: Path) -> None:
    from utils.modeling import load_modeling_dataset

    full = load_modeling_dataset(CASE, "fwd_ret_1d")
    reduced = load_modeling_dataset(CASE, "fwd_ret_1d", max_symbols=4)

    assert _windows(reduced.splits) == _windows(full.splits)


def test_a_reduced_load_agrees_with_the_window_the_backtest_prices_on(
    seeded_case_study: Path,
) -> None:
    """canonical_window 会读取完整标签 parquet；预览运行也必须落在相同日期上。"""
    from case_studies.utils.cv_window import canonical_window
    from utils.modeling import load_modeling_dataset

    reduced = load_modeling_dataset(CASE, "fwd_ret_1d", max_symbols=4)
    window = canonical_window(CASE, "fwd_ret_1d")

    assert window is not None
    starts = [s["val_start"].date() for s in reduced.splits]
    ends = [s["val_end"].date() for s in reduced.splits]
    assert (min(starts), max(ends)) == window
