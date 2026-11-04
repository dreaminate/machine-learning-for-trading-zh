"""所有模型族的预测制品都使用相同的时间戳数据类型。

`gbm`、`linear` 和 `tabular_dl` 写入 `Datetime(_, 'UTC')`；`deep_learning` 则通过 `flush_fold_predictions` 进入注册表，其日期来自 numpy 的 `datetime64` 数组，因此不带时区信息。2026-08-28 对 crypto_perps_funding 的测量显示：578 个制品带 UTC 时区，100 个制品不带时区；它们的标签、数据拆分、折、19 个标的、2,189 个决策时点均相同，时间瞬间也一致。带时区值不会等于不带时区值，因此两类模型间按 (timestamp, symbol) 精确连接会返回空结果；假定案例研究内所有制品使用相同数据类型的代码会丢弃数据行，却不会报错。
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.registry.store import _timestamps_as_utc


def _frame(zone: str | None) -> pl.DataFrame:
    stamps = [dt.datetime(2024, 1, 1, 8), dt.datetime(2024, 1, 1, 16)]
    frame = pl.DataFrame({"timestamp": stamps, "symbol": ["BTC", "ETH"], "y_score": [0.1, 0.2]})
    if zone is None:
        return frame
    return frame.with_columns(pl.col("timestamp").dt.replace_time_zone(zone))


def test_a_naive_decision_time_is_localized_not_converted() -> None:
    localized = _timestamps_as_utc(_frame(None))

    assert localized.schema["timestamp"].time_zone == "UTC"
    assert localized["timestamp"].dt.replace_time_zone(None).to_list() == (
        _frame(None)["timestamp"].to_list()
    )


def test_the_two_families_join_after_normalization() -> None:
    naive = _timestamps_as_utc(_frame(None))
    aware = _timestamps_as_utc(_frame("UTC").rename({"y_score": "y_score_other"}))

    assert naive.join(aware, on=["timestamp", "symbol"], how="inner").height == 2


def test_normalizing_does_not_move_the_artifact_digest() -> None:
    """value_digest 不区分时区，因此改写后的制品仍保持原身份。

    因此该转换可以放在写入端，而不会触发既有磁盘预测集的不可变制品检查。
    """
    assert value_digest(_frame(None)) == value_digest(_timestamps_as_utc(_frame(None)))


def test_an_already_aware_frame_and_its_time_unit_are_left_alone() -> None:
    """有意不转换时间单位：value_digest *会*区分时间单位。"""
    aware_ms = _frame("UTC").with_columns(pl.col("timestamp").dt.cast_time_unit("ms"))

    assert _timestamps_as_utc(aware_ms).schema == aware_ms.schema


def test_a_frame_with_no_time_column_passes_through() -> None:
    frame = pl.DataFrame({"symbol": ["BTC"], "y_score": [0.1]})

    assert _timestamps_as_utc(frame).equals(frame)


def test_a_pandas_frame_is_localized_in_place_rather_than_skipped() -> None:
    """旧版分支和版本化分支中的 pandas 输入都不会被转换。

    若只标准化 Polars 数据帧，这两条路径仍会写入不带时区的时间戳，并记录不带时区的 `schema_json`；本测试正是要排除此类不一致。
    """
    import pandas as pd

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 08:00", "2024-01-01 16:00"]),
            "symbol": ["BTC", "ETH"],
            "prediction": [0.1, 0.2],
        }
    )

    localized = _timestamps_as_utc(frame)

    # 时间单位由 pandas 自身决定，且会随版本变化；本测试固定验证的是时区。
    assert localized["timestamp"].dt.tz is not None
    assert str(localized["timestamp"].dtype).endswith(", UTC]")
    assert pl.from_pandas(localized).schema["timestamp"].time_zone == "UTC"
    # 原地处理，不转换对象：调用方的数据帧类型保持不变。
    assert isinstance(localized, pd.DataFrame)
    # 时间瞬间也保持不变。
    assert localized["timestamp"].dt.tz_localize(None).tolist() == frame["timestamp"].tolist()


def test_an_already_aware_pandas_frame_is_left_alone() -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 08:00"]).tz_localize("UTC"),
            "symbol": ["BTC"],
            "prediction": [0.1],
        }
    )

    assert _timestamps_as_utc(frame) is frame


def test_none_passes_through() -> None:
    """旧版路径允许 `register_prediction_set` 接受 predictions=None。"""
    assert _timestamps_as_utc(None) is None


# ---------------------------------------------------------------------------
# 第三种类型：`pl.Date` 列不含时区，无需由不带时区的分支修正。
#
# 2026-09-14 对 us_equities_panel 的测量显示：688 个预测制品使用
# `Date`（gbm 600、linear 64、tabular_dl 24），42 个使用
# `Datetime(us, 'UTC')`（deep_learning 40、latent_factors 2）；二者覆盖相同的
# 4,031 个决策日期，且所有带时区的值都位于午夜。
# `Date` 不等于 `Datetime`，因此跨这两种类型连接会失败：polars 会因连接键类型混杂而抛出 SchemaError；若调用方绕过此错误或通过 pandas 处理数据帧，就会丢失数据行。
#
# 类型扩展只在读取时执行。与更改时区标记不同，它会改变 `value_digest`，因此写入端必须继续保留 `Date` 类型，否则这三个模型族登记的所有制品都会改变身份。
# ---------------------------------------------------------------------------


def _date_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [dt.date(2024, 1, 1), dt.date(2024, 1, 2)],
            "symbol": ["BTC", "ETH"],
            "y_score": [0.1, 0.2],
        }
    )


def test_the_writer_leaves_a_date_column_alone() -> None:
    """默认关闭，因为在写入路径上扩展时间戳类型会改变已有制品的身份。"""
    assert _timestamps_as_utc(_date_frame()).schema["timestamp"] == pl.Date


def test_widening_a_date_column_would_move_the_digest() -> None:
    """说明为什么需要显式标记，而不是让写入端无条件执行该转换。"""
    widened = _timestamps_as_utc(_date_frame(), widen_dates=True)

    assert value_digest(widened) != value_digest(_date_frame())


def test_a_read_widens_a_date_column_to_the_aware_form() -> None:
    widened = _timestamps_as_utc(_date_frame(), widen_dates=True)

    assert widened.schema["timestamp"] == pl.Datetime("us", "UTC")
    assert widened["timestamp"].dt.date().to_list() == _date_frame()["timestamp"].to_list()


def test_the_date_and_datetime_families_join_after_widening() -> None:
    dated = _timestamps_as_utc(_date_frame(), widen_dates=True)
    aware = _timestamps_as_utc(
        _date_frame()
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
        .rename({"y_score": "y_score_other"}),
        widen_dates=True,
    )

    assert dated.join(aware, on=["timestamp", "symbol"], how="inner").height == 2


def test_without_widening_the_join_across_the_families_raises() -> None:
    """Polars 会拒绝数据类型混杂的连接操作，而非直接丢弃数据行。

    值得固定验证这一行为：本模块要解决的时区混用问题会返回空数据帧，因此同一缺陷的两种情况会以不同方式失败。若调用方捕获或绕过 SchemaError，或通过 pandas 处理数据帧，仍会出现静默丢失数据行的问题。
    """
    aware = (
        _date_frame()
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
        .rename({"y_score": "y_score_other"})
    )

    with pytest.raises(pl.exceptions.SchemaError):
        _date_frame().join(aware, on=["timestamp", "symbol"], how="inner")


def test_widening_does_not_change_the_frame_the_backtest_engine_sees() -> None:
    """读取端的时间戳扩展不会改变回测结果。

    `normalize_prediction_columns` 会将 `Date` 转换为不带时区的 `Datetime('us')`，并去除带时区列的时区信息，因此两者传入引擎的数据帧相同。扩展前后登记的数据行在读取时也会保持一致。
    """
    from case_studies.utils.backtest_runner import normalize_prediction_columns

    as_written = normalize_prediction_columns(_date_frame())
    as_read = normalize_prediction_columns(_timestamps_as_utc(_date_frame(), widen_dates=True))

    assert as_read.equals(as_written)


def test_widening_reaches_the_other_declared_time_columns() -> None:
    frame = pl.DataFrame({"date": [dt.date(2024, 1, 1)], "symbol": ["BTC"], "y_score": [0.1]})

    assert _timestamps_as_utc(frame, widen_dates=True).schema["date"] == pl.Datetime("us", "UTC")
