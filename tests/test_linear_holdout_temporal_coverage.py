"""在线性模型族留出期上，对按折分区的时序制品进行何种检查。

`crypto_perps_funding` 和 `sp500_options` 都有线性模型排名第一项，但此前在这里重拟合留出期时，二者都会因“自定义交叉验证与按折分区的时序特征不兼容”而被拒绝。检查逻辑询问第 04 阶段制品是否声明了与留出期几何结构相同的折，但它本来就不会这样声明：留出折是在第 04 阶段运行之后才推导出来的。特征按（实体、日期）连接，因此实际能够回答且有意义的问题是：制品是否包含覆盖运行训练期和评估期日期范围的行。
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from case_studies.utils.linear import _require_holdout_temporal_features

TIMESTAMPS = pl.datetime_range(
    pl.datetime(2020, 1, 1), pl.datetime(2024, 12, 31), interval="1mo", eager=True
)

# 制品自身的折就是验证折。它不会声明边界与留出期相同的折——这正是关键所在——因此留出期数据行会沿用一个几何结构未被该制品声明的折编号。
HOLDOUT_FOLD_ID = 2

HOLDOUT_SPLIT = {
    "fold": HOLDOUT_FOLD_ID,
    "train_start": "2020-01-01T00:00:00",
    "train_end": "2023-11-01T00:00:00",
    "val_start": "2024-01-01T00:00:00",
    "val_end": "2024-12-01T00:00:00",
}


def _mds(temporal_dates: pl.Series) -> Any:
    """检查仅读取这五个字段，不读取其他内容。"""
    return SimpleNamespace(
        dataset=pl.DataFrame({"timestamp": TIMESTAMPS}),
        date_col="timestamp",
        temporal_by_fold=pl.DataFrame(
            {
                "fold": [HOLDOUT_FOLD_ID] * len(temporal_dates),
                "timestamp": temporal_dates,
            }
        ),
        temporal_keys=("symbol", "timestamp"),
        temporal_feature_names=("kalman_trend", "arima_forecast"),
        # 有意只声明验证折，不声明留出期几何结构。
        # 兼容性检查会读取此字段并拒绝；覆盖检查则不会读取。
        temporal_artifact_splits=[
            {
                "fold": 0,
                "train_start": "2020-01-01T00:00:00",
                "train_end": "2021-12-01T00:00:00",
                "val_start": "2022-01-01T00:00:00",
                "val_end": "2022-12-01T00:00:00",
            },
            {
                "fold": 1,
                "train_start": "2020-01-01T00:00:00",
                "train_end": "2022-12-01T00:00:00",
                "val_start": "2023-01-01T00:00:00",
                "val_end": "2023-12-01T00:00:00",
            },
        ],
    )


def test_a_holdout_fold_the_artifact_never_declares_is_accepted_when_its_rows_cover_it() -> None:
    """曾阻断两条流程的错误拒绝：要求制品声明其无法声明的几何结构，却忽略了它实际包含的行。"""
    _require_holdout_temporal_features(_mds(TIMESTAMPS), dict(HOLDOUT_SPLIT))


def test_an_artifact_that_stops_before_the_holdout_window_is_refused() -> None:
    """验证失败方向：覆盖检查是真正的检查，而非绕过此前限制的路径。

    制品仅覆盖训练窗口，而没有任何评估窗口数据；这正会导致留出期模型使用真实特征拟合，却在空值上评分。
    """
    short = TIMESTAMPS.filter(TIMESTAMPS.lt(datetime(2023, 12, 1)))
    with pytest.raises(ValueError, match="not covered by the fold-scoped temporal artifact"):
        _require_holdout_temporal_features(_mds(short), dict(HOLDOUT_SPLIT))


def test_the_refusal_does_not_tell_a_reader_to_regenerate_stage_04() -> None:
    """The old message said to generate the holdout fold in stage 04 before locking.

    That is the one action that is wrong here: it moves a digest the
    selection was made under, and buys a declaration this check does not read. A refusal whose
    suggested remedy is a defect is worse than a bare refusal.
    """
    short = TIMESTAMPS.filter(TIMESTAMPS.lt(datetime(2023, 12, 1)))
    with pytest.raises(ValueError) as raised:
        _require_holdout_temporal_features(_mds(short), dict(HOLDOUT_SPLIT))
    assert "do NOT regenerate the artifact" in str(raised.value)


def test_a_case_study_without_fold_scoped_temporal_features_is_untouched() -> None:
    mds = _mds(TIMESTAMPS)
    mds.temporal_by_fold = None
    _require_holdout_temporal_features(mds, dict(HOLDOUT_SPLIT))
