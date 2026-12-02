"""ETF 部署循环只能用当时已公布的宏观值构造特征。

`25_live_trading/_etfs_features.py` 应复现 `case_studies/etfs/03_financial_features.py` 的金融特征子集。案例先按 `config/setup.yaml` 规定的滞后调整每个收益率曲线观测的时间戳，再向后做 as-of 连接，使每个交易时段只读取截至前一天已发布的最新值。旧实盘模块按交易日当天连接，而 FRED 当天收盘时尚未公布该值，训练面板会出现前视信息，部署时实际提供的特征也与拟合时不同。

测试直接检查信息可用性。对交易日 *t* 分别用整条曲线、以及截至 *t - 1* 已公布且在 *t* 收盘时确实可见的曲线计算特征，三个市场状态列都应相同。若代码读取当日值，截短后的序列会退回上一次公布值，两次结果就会不同。
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "25_live_trading"))

from _etfs_features import _add_regime_indicators  # noqa: E402

REGIME_COLUMNS = ["regime", "yield_curve_slope", "yield_curve_zscore"]
START = date(2015, 1, 1)
N_CALENDAR_DAYS = 1200
PROBES = (400, 600, 820)


def _calendar_curve(seed: int = 0) -> pl.DataFrame:
    """每个自然日一行，按 `data/macro/download.py` 的写法向前填充。

    用随机游走生成互不重复的数值，以便区分读到的是会话当天的值还是前一天的值。
    """
    rng = np.random.default_rng(seed)
    days = [START + timedelta(d) for d in range(N_CALENDAR_DAYS)]
    business = [d for d in days if d.weekday() < 5]
    published = pl.DataFrame(
        {
            "timestamp": business,
            "slope": np.cumsum(rng.normal(0, 0.0006, len(business))) + 0.01,
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    return (
        pl.DataFrame({"timestamp": days})
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        .join_asof(published.sort("timestamp"), on="timestamp", strategy="backward")
        .drop_nulls("slope")
    )


def _sessions(curve: pl.DataFrame) -> pl.DataFrame:
    return curve.filter(pl.col("timestamp").dt.weekday() <= 5).select("timestamp")


@pytest.mark.parametrize("probe", PROBES)
def test_a_session_reads_no_yield_curve_value_published_after_the_previous_day(
    probe: int,
) -> None:
    curve = _calendar_curve()
    sessions = _sessions(curve)
    session = sessions["timestamp"][probe]
    visible_through = session - timedelta(days=1)

    whole = _add_regime_indicators(sessions, curve).filter(pl.col("timestamp") == session)
    visible = _add_regime_indicators(
        sessions.filter(pl.col("timestamp") <= session),
        curve.filter(pl.col("timestamp") <= visible_through),
    ).filter(pl.col("timestamp") == session)

    assert whole.height == 1 and visible.height == 1
    for column in REGIME_COLUMNS:
        assert whole[column][0] is not None, f"{column} is null at the probe session"
        assert whole[column][0] == pytest.approx(visible[column][0], abs=1e-12, nan_ok=False), (
            f"{column} at {session:%Y-%m-%d} needs a value published that same session: "
            f"{whole[column][0]} with the whole curve against {visible[column][0]} "
            f"with what the loop can see at the close"
        )


def test_the_live_module_takes_its_macro_lag_and_threshold_from_the_case_study_config() -> None:
    """两个常量应从案例自身的配置中统一读取，避免定义发生漂移。"""
    import _etfs_features as live
    import yaml

    setup = yaml.safe_load((ROOT / "case_studies" / "etfs" / "config" / "setup.yaml").read_text())
    assert setup["features"]["regime_threshold"] == live.REGIME_THRESHOLD
    assert (
        setup["modeling"]["latent_factors"]["macro_context"]["availability_lag_days"]
        == live.MACRO_LAG_DAYS
    )
