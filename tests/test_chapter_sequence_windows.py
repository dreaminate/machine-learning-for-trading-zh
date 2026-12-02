"""序列窗口必须包含目标标记日期对应的那一行。

``create_sequences_multi_asset`` 和 ``create_patched_sequences_multi_asset`` 曾以 ``features[i - lookback : i]`` 预测 ``targets[i]``，导致窗口缺少决策日当天的特征。这些 Notebook 的标签是在决策日标记的前向收益，预测时已经能观测到当天的特征。Ridge 基准展平同一窗口，表格模型以第 ``i`` 行作为设计矩阵的样本，Darts 预测器也以截至 ``i`` 的序列为条件。旧实现的序列模型比其他参照模型少用一期特征，而原来的代码和章节都没有说明。

测试固定两个构造函数的末行对齐方式。旧切片会在最后一行的断言处失败。

这一规则针对作为特征输入的设计矩阵。``09_foundation_models.prepare_univariate_contexts`` 特意将历史截在 ``i - 1``，因为它从决策日起向前外推，预测路径从 ``i`` 开始，覆盖的日期与标签一致。作为特征的窗口要包含 ``i`` 行；从 ``i`` 开始预测的历史则止于它之前。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_dl_sequences():
    spec = importlib.util.spec_from_file_location(
        "ch13_dl_sequences", REPO / "13_dl_time_series" / "dl_sequences.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dl_sequences():
    return _load_dl_sequences()


@pytest.fixture
def panel() -> pl.DataFrame:
    """两个标的、30 个交易时段，特征可标识各自所在的行。"""
    dates = pl.datetime_range(
        pl.datetime(2024, 1, 1), pl.datetime(2024, 1, 30), interval="1d", eager=True
    )
    frames = []
    for offset, symbol in enumerate(("AAA", "BBB")):
        frames.append(
            pl.DataFrame(
                {
                    "timestamp": dates,
                    "symbol": [symbol] * len(dates),
                    # f0 等于所在行的位置，可直接从窗口读取它覆盖的行，识别错位一行的问题。
                    "f0": [float(i + 1000 * offset) for i in range(len(dates))],
                    "f1": [float(2 * i + 1000 * offset) for i in range(len(dates))],
                    "target": [float(i) / 100.0 for i in range(len(dates))],
                }
            )
        )
    return pl.concat(frames)


def test_window_ends_on_the_target_row(dl_sequences, panel: pl.DataFrame) -> None:
    lookback = 4
    X, y, timestamps, symbols = dl_sequences.create_sequences_multi_asset(
        panel, ["f0", "f1"], "target", lookback
    )
    assert X.shape == (len(X), lookback, 2)

    for window, target, timestamp, symbol in zip(X, y, timestamps, symbols):
        row = panel.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == timestamp))
        assert row.height == 1
        # 决策行本身的特征应出现在窗口末端。
        assert window[-1, 0] == pytest.approx(row["f0"][0])
        assert window[-1, 1] == pytest.approx(row["f1"][0])
        # 窗口还应恰好包含决策行之前的 lookback - 1 行。
        assert window[0, 0] == pytest.approx(row["f0"][0] - (lookback - 1))
        assert target == pytest.approx(row["target"][0])


def test_patched_window_ends_on_the_target_row(dl_sequences, panel: pl.DataFrame) -> None:
    lookback, patch_size = 4, 2
    X, y, timestamps, symbols = dl_sequences.create_patched_sequences_multi_asset(
        panel, ["f0", "f1"], "target", lookback, patch_size
    )
    assert X.shape == (len(X), lookback // patch_size, patch_size * 2)

    for window, timestamp, symbol in zip(X, timestamps, symbols):
        row = panel.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == timestamp))
        # 每个位置有 [f0, f1] 两个特征。重排为 patch 后，决策行的 f0 位于最后一个 patch 的倒数第二个元素。
        flat = window.reshape(-1)
        assert flat[-2] == pytest.approx(row["f0"][0])
        assert flat[0] == pytest.approx(row["f0"][0] - (lookback - 1))


def test_both_builders_cover_the_same_rows(dl_sequences, panel: pl.DataFrame) -> None:
    lookback = 4
    plain = dl_sequences.create_sequences_multi_asset(panel, ["f0", "f1"], "target", lookback)
    patched = dl_sequences.create_patched_sequences_multi_asset(
        panel, ["f0", "f1"], "target", lookback, 2
    )
    order_plain = np.lexsort((plain[3].astype(str), plain[2]))
    order_patched = np.lexsort((patched[3].astype(str), patched[2]))
    assert np.array_equal(plain[2][order_plain], patched[2][order_patched])
    assert np.array_equal(plain[1][order_plain], patched[1][order_patched])
    assert np.allclose(
        plain[0][order_plain].reshape(len(plain[0]), -1),
        patched[0][order_patched].reshape(len(patched[0]), -1),
    )


def test_the_earliest_window_is_the_one_that_fits(dl_sequences, panel: pl.DataFrame) -> None:
    """第一个完整窗口应止于 lookback - 1 行。

    将窗口末端对齐到目标行后，每个标的都可提前一行产生首个样本：第 0 至 lookback - 1 行构成第一个窗口。若两个循环仍从 lookback 开始，每个标的最早可用的样本都会被悄然丢弃，输出的结构看起来却仍然正常。
    """
    lookback = 4
    for builder, args in (
        (dl_sequences.create_sequences_multi_asset, ()),
        (dl_sequences.create_patched_sequences_multi_asset, (2,)),
    ):
        X, _, timestamps, symbols = builder(panel, ["f0", "f1"], "target", lookback, *args)
        for symbol in ("AAA", "BBB"):
            own = timestamps[symbols == symbol]
            expected = panel.filter(pl.col("symbol") == symbol).sort("timestamp")["timestamp"]
            assert own.min() == expected[lookback - 1]
            assert len(own) == len(expected) - (lookback - 1)
        assert len(X) == 2 * (panel.height // 2 - (lookback - 1))


def test_a_symbol_with_exactly_one_window_is_kept(dl_sequences, panel: pl.DataFrame) -> None:
    """恰好 lookback 行就能形成一个窗口，旧长度检查会排除这种情况。

    窗口曾止于目标行之前，那时需要 lookback + 1 行。现在目标行本身也在窗口内，原条件就多要求了一行，使只有一份完整窗口历史的标的从面板中完全消失。
    """
    lookback = 4
    short = panel.filter(pl.col("symbol") == "AAA").sort("timestamp").head(lookback)
    for builder, args in (
        (dl_sequences.create_sequences_multi_asset, ()),
        (dl_sequences.create_patched_sequences_multi_asset, (2,)),
    ):
        X, y, timestamps, _ = builder(short, ["f0", "f1"], "target", lookback, *args)
        assert len(X) == 1
        assert timestamps[0] == short["timestamp"][lookback - 1]
        assert y[0] == pytest.approx(short["target"][lookback - 1])
