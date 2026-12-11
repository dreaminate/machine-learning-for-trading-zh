"""The interval the label predicts is the interval the strategy holds, and both are VWAP.

The labels were built as `mid_close[t+15] / mid_close[t+1]` on the
minute grid while the backtest filled on a fifteen-minute clock and held `[t+15, t+30]`. The two
intervals shared a single instant. What hid it for months is that both were fifteen minutes long
and nothing printed distinguished them, so this pins the arithmetic rather than the description.

Two properties, and the second is the one the old code failed:

* the legs are **traded** prices - the volume-weighted price of the fill minute, not a quote
  midpoint, because a midpoint is not a price anything transacted at; and
* the span from entry fill to exit fill is the **declared horizon**, not the horizon minus a
  bar. `HORIZONS[name] - BAR` is what produced a fourteen-minute `fwd_ret_15m`, and it read as
  fifteen to anyone who saw the subtraction and rounded it.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from ml4t.engineer.labeling import fixed_time_horizon_labels


def _minutes(vwaps: list[float | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": pl.datetime_range(
                pl.datetime(2021, 3, 1, 10, 0),
                pl.datetime(2021, 3, 1, 10, 0) + pl.duration(minutes=len(vwaps) - 1),
                "1m",
                eager=True,
            ),
            "symbol": ["AAPL"] * len(vwaps),
            "vwap": vwaps,
        }
    )


def _label(frame: pl.DataFrame, horizon: str) -> pl.DataFrame:
    """笔记本中的构造方式：入场时间为向前一个 bar，退出时间为入场后的 `horizon`。"""
    priced = frame.with_columns(
        pl.col("vwap").shift(-1).over("symbol").alias("entry_vwap")
    ).drop_nulls("entry_vwap")
    return fixed_time_horizon_labels(
        priced,
        horizon=horizon,
        method="returns",
        price_col="entry_vwap",
        group_col=["symbol"],
        timestamp_col="timestamp",
        tolerance="0s",
    ).rename({f"label_return_{horizon}": "label"})


@pytest.mark.filterwarnings("ignore:Sortedness of columns")
def test_the_label_spans_entry_fill_to_exit_fill():
    """`fwd_ret_15m[t]` 等于 `vwap[t+16] / vwap[t+1] - 1`，对应 15 分钟的敞口。"""
    prices = [100.0 + i for i in range(20)]
    out = _label(_minutes(prices), "15m").drop_nulls("label")
    first = out.row(0, named=True)
    assert first["timestamp"] == datetime(2021, 3, 1, 10, 0)
    assert first["label"] == pytest.approx(prices[16] / prices[1] - 1)
    # 明确排除旧约定计算出的 14 分钟结果。
    assert first["label"] != pytest.approx(prices[15] / prices[1] - 1)


@pytest.mark.filterwarnings("ignore:Sortedness of columns")
def test_the_exit_of_one_decision_is_the_entry_of_the_next():
    """相邻的 15 分钟决策彼此相接但不重叠，因此敞口恰好等于声明期限，不多也不少一根 bar。"""
    prices = [100.0 + i for i in range(40)]
    out = _label(_minutes(prices), "15m").drop_nulls("label")
    rows = {r["timestamp"]: r for r in out.iter_rows(named=True)}
    t0 = datetime(2021, 3, 1, 10, 0)
    first, second = rows[t0], rows[t0 + timedelta(minutes=15)]
    assert first["label"] == pytest.approx(prices[16] / prices[1] - 1)
    assert second["label"] == pytest.approx(prices[31] / prices[16] - 1)


@pytest.mark.filterwarnings("ignore:Sortedness of columns")
def test_a_minute_that_did_not_trade_carries_no_label():
    """任一腿没有 VWAP，就代表未成交；不能用替代价格填充。

    在 t 收盘时，没人能知道 t+1 是否会有成交；因此填补缺口会把决策时不可获得的信息写入标签。
    """
    prices: list[float | None] = [100.0 + i for i in range(20)]
    prices[1] = None  # t=0 决策对应的入场分钟没有成交
    out = _label(_minutes(prices), "15m")
    labelled = set(out.filter(pl.col("label").is_not_null())["timestamp"].to_list())
    # 10:00 的决策原本会在 10:01 成交，但该分钟没有交易。
    assert datetime(2021, 3, 1, 10, 0) not in labelled
    # 相邻时点不受影响：该缺口只会移除一次决策，不会移除整条序列。
    assert datetime(2021, 3, 1, 10, 1) in labelled


class TestTheDecisionGridIsBuiltFromTheDeclaration:
    """由已声明的频率构建决策日程，而非依据面板自身的间隔。

    在 stefan-jansen/machine-learning-for-trading#736 修复之前，本测试固定验证的是相反行为。解析器会原样返回日内面板的时间戳，理由是数据已经具有正确粒度，因此 `rebalance_step` 会直接对传入时间戳抽稀。这样一来，分钟网格上的步长 4 就表示 4 分钟，而非 60 分钟；“预测结果在决策网格上生成”只是一个此前没有强制检查的前提。

    现在会在源头强制执行：根据频率标记构建日程，因此无论面板分辨率如何，都会产生相同决策。本组测试固定验证检查的方式：明确断言旧代码产生的结果已消失，而非仅仅不再断言它。
    """

    @staticmethod
    def _panel(minutes: int, count: int) -> pl.Series:
        start = datetime(2021, 3, 1, 9, 30)
        return pl.Series(
            "ts", [start + timedelta(minutes=minutes * i) for i in range(count)]
        ).sort()

    def test_a_fifteen_minute_cadence_decides_every_fifteen_minutes(self):
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        schedule = resolve_rebalance_timestamps(self._panel(15, 16), "15_minute")
        assert schedule.diff().drop_nulls().unique().to_list() == [timedelta(minutes=15)]

    def test_a_minute_panel_gives_the_same_schedule_as_a_fifteen_minute_one(self):
        """面板分辨率不再决定交易频率，这就是本次修复的全部内容。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        coarse = resolve_rebalance_timestamps(self._panel(15, 16), "15_minute")
        fine = resolve_rebalance_timestamps(self._panel(1, 16 * 15), "15_minute")
        assert fine.to_list() == coarse.to_list()

    def test_a_minute_panel_no_longer_trades_every_four_minutes(self):
        """断言旧代码产生的结果已消失，而非放任不检查。"""
        from case_studies.utils.backtest_loaders import resolve_decision_schedule

        schedule = resolve_decision_schedule(self._panel(1, 64 * 15), "15_minute", 4)
        gaps = schedule.diff().drop_nulls().unique().to_list()
        assert gaps == [timedelta(hours=1)]
        assert gaps != [timedelta(minutes=4)]


class TestTheWindowIsOneBarWiderThanItsName:
    """t 时点的标签会读取 t+H+1 的报价，因此每项从标签推导出的隔离区间都必须覆盖 H+1。

    入场腿使用决策后一个 bar 的 VWAP，退出腿则在入场后 H 个间隔，因此窗口为 `[t+1, t+H+1]`，宽度为 H 分钟；但其结束位置比标签名称所示期限多一根 bar。由此带来两个后果，而旧约定都处理错了：一个交易时段会少计 H+1 行，而非 H 行；清除或隔离 H 分钟会使最后一根训练 bar 留在首个验证标签的窗口内。

    RoboRev job #17885。
    """

    @staticmethod
    def _session(bars: int) -> pl.DataFrame:
        start = datetime(2024, 1, 2, 9, 30)
        return pl.DataFrame(
            {
                "symbol": ["A"] * bars,
                "session_date": [start.date()] * bars,
                "timestamp": [start + timedelta(minutes=i) for i in range(bars)],
                "vwap": [100.0 + i for i in range(bars)],
            }
        )

    def _label(self, bars: int, horizon_minutes: int) -> pl.DataFrame:
        from ml4t.engineer.labeling import fixed_time_horizon_labels

        group = ["symbol", "session_date"]
        priced = (
            self._session(bars)
            .with_columns(pl.col("vwap").shift(-1).over(group).alias("entry_vwap"))
            .drop_nulls("entry_vwap")
        )
        return fixed_time_horizon_labels(
            priced,
            horizon=f"{horizon_minutes}m",
            method="returns",
            price_col="entry_vwap",
            group_col=group,
            timestamp_col="timestamp",
            tolerance="0s",
        )

    def test_a_session_goes_short_by_the_horizon_plus_the_entry_bar(self):
        """这是 `02_labels` 第 D 节断言的行数；在 H 处会恰好多一行，因此触发异常。"""
        bars, horizon = 12, 3
        out = self._label(bars, horizon)
        column = next(c for c in out.columns if c.startswith("label_return"))
        assert bars - out[column].drop_nulls().len() == horizon + 1

    def test_the_last_quote_the_label_reads_is_one_bar_past_the_horizon(self):
        """直接使用精心选择的价格，确保两条腿各自清晰可辨。"""
        horizon = 3
        out = self._label(12, horizon)
        column = next(c for c in out.columns if c.startswith("label_return"))
        first = out.sort("timestamp").row(0, named=True)
        # vwap 为 100 + i，因此入场腿是 09:31 的报价，退出腿是 09:34——即 t + H + 1 的 bar，而非 t + H 的 bar。
        assert first["entry_vwap"] == 101.0
        assert first[column] == pytest.approx(104.0 / 101.0 - 1)

    def test_the_declared_buffer_covers_the_window(self):
        """setup.yaml 必须清除标签实际读取的区间，该区间比标签名称所示期限多一根 bar。"""
        import yaml

        setup = yaml.safe_load(
            Path("case_studies/nasdaq100_microstructure/config/setup.yaml").read_text()
        )
        labels = setup["labels"]
        buffers = {labels["primary"]: labels["buffer"], **labels["variant_buffers"]}
        for name, declared in buffers.items():
            horizon = int(re.search(r"(\d+)m$", name).group(1))
            assert declared == f"{horizon + 1}min", (name, declared)

    def test_the_horizon_is_the_label_name_and_not_the_buffer(self):
        """`resolve_label_horizon` falls back to the buffer, so a wider purge lengthens the return.

        The buffer has to exceed the horizon here, and the fallback turns that into a silent
        redefinition: with no `labels.horizons`, a 16-minute purge made `fwd_ret_15m` a
        SIXTEEN-minute return that `05_evaluation` and every downstream reader still called
        fifteen. The horizons are declared for that reason and this asserts both halves of the
        pair, so widening one without the other fails here. RoboRev job #17887.
        """
        import yaml

        from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon

        setup = yaml.safe_load(
            Path("case_studies/nasdaq100_microstructure/config/setup.yaml").read_text()
        )
        for name in [setup["labels"]["primary"], *setup["labels"]["variants"]]:
            stated = int(re.search(r"(\d+)m$", name).group(1))
            assert resolve_label_horizon("nasdaq100_microstructure", name, setup) == f"{stated}min"
            assert (
                resolve_label_buffer("nasdaq100_microstructure", name, setup) == f"{stated + 1}min"
            )


class TestNoConsumerReadsThePurgeAsTheHorizon:
    """The two differ by a bar here, so every reader has to take the one it means.

    They were equal in every case study until this one needed a purge wider than its
    horizon, so reading either was correct and `01_feasibility_analysis`,
    `04_model_based_features` and `05_evaluation` all read the buffer. Once they differ that
    puts 6, 16 and 61 minutes on a figure axis, an IC sampling step and a HAC bandwidth under
    labels called 5, 15 and 60. RoboRev jobs #17888 and #17889.
    """

    SETUP = Path("case_studies/nasdaq100_microstructure/config/setup.yaml")

    def _labels(self) -> dict:
        import yaml

        return yaml.safe_load(self.SETUP.read_text())["labels"]

    def test_the_two_are_declared_separately_and_differ(self):
        labels = self._labels()
        buffers = {labels["primary"]: labels["buffer"], **labels["variant_buffers"]}
        for name, horizon in labels["horizons"].items():
            assert buffers[name] != horizon, (
                f"{name}: purge equals horizon, so nothing distinguishes the interval the "
                "label measures from the interval that has to be held back"
            )

    def test_every_horizon_name_resolves_from_horizons_and_every_purge_name_from_the_buffer(
        self,
    ):
        """按每项赋值逐一检查，因为全文件搜索无法在此类回归时失败。

        `05_evaluation` 合理地同时读取这两个键，因此即使 `LABEL_HORIZON` 又从 buffer 解析，只要 `LABEL_HORIZONS` 映射仍在，下方搜索也会找到 `horizons` 并通过。真正有效的不变量是逐名称检查：名称表示预测期限的常量不得从清除窗口解析；名称表示清除窗口或 buffer 的常量不得从预测期限解析。RoboRev jobs #17888、#17889，以及本测试的后续修订。
        """
        purge_keys = ('["buffer"]', "variant_buffers")
        checked = 0
        for stem in ("01_feasibility_analysis", "04_model_based_features", "05_evaluation"):
            source = Path(f"case_studies/nasdaq100_microstructure/{stem}.py").read_text()
            for line in source.splitlines():
                code = line.split("#", 1)[0]
                match = re.match(r"\s*([A-Z][A-Z0-9_]*)\s*=\s*(.+)$", code)
                if match is None:
                    continue
                name, rhs = match.group(1), match.group(2)
                if "HORIZON" in name:
                    assert not any(key in rhs for key in purge_keys), (
                        f"{stem}: {name} is resolved from the purge, which is one bar wider "
                        "than the interval its name claims"
                    )
                    checked += 1
                if "PURGE" in name or "BUFFER" in name:
                    assert '["horizons"]' not in rhs, (
                        f"{stem}: {name} is resolved from the outcome horizon, so it purges "
                        "one bar less than the label reads"
                    )
                    checked += 1
        assert checked >= 4, f"only {checked} declarations inspected; the pattern stopped matching"

    def test_the_notebooks_take_their_horizons_from_the_horizons(self):
        """源代码检查，结构与 tests/test_holdout_boundary.py 中的相同。

        本测试排除读取方从 `buffer` 或 `variant_buffers` 解析结果期限的情况；这种错误无法从数值输出中看出，因为所有数值仍能正常渲染，只是标签名称已无法描述其实际期限。
        """
        for stem in ("01_feasibility_analysis", "04_model_based_features", "05_evaluation"):
            source = Path(f"case_studies/nasdaq100_microstructure/{stem}.py").read_text()
            code = "\n".join(
                line for line in source.splitlines() if not line.lstrip().startswith("#")
            )
            assert '["horizons"]' in code, f"{stem} resolves no declared horizon"
            assert "variant_buffers" not in code, (
                f"{stem} reads labels.variant_buffers, which is the purge and not the horizon"
            )
