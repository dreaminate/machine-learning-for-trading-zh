"""日内标签的重叠量应按其所测序列的时间步长计数。

``compute_ic_uncertainty(horizon=...)`` 会根据 IC 序列的观测数设置 HAC 带宽和自助法分块；该序列中每个不同的预测时间戳对应一个 IC。此处先后出现了两个问题：

* 预测期限曾从标签名称解析，而 ``m`` 同时表示分钟和月份。``fwd_ret_1m`` 是一个月，因此 ``m`` 被解析为 21 个交易日；``fwd_ret_15m`` 则是 15 分钟，却解析为 315，导致每个 nasdaq100 信息系数都使用 314 阶滞后标准误和包含 315 个观测的自助法分块。
* 第一版修复将声明的缓冲期除以 ``decision.bar_frequency``。但这个值表示再平衡频率，而非序列的时间步长：nasdaq100 每 15 分钟再平衡一次，却在构建特征所用的一分钟网格上登记预测。这样会将过宽的区间改成过窄的区间：对于一分钟序列，60 分钟标签会重叠 60 个观测，而非 4 个。

因此，除数应根据时间戳本身测定。本组测试固定了该行为，并确保八个日频、周频和月频案例研究仍按原有方式从标签名称解析期限。
"""

from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

from case_studies.utils.registry.metrics import (
    _duration_seconds,
    _infer_horizon_from_label,
    _observation_step_seconds,
    compute_prediction_fold_metrics,
    horizon_in_observations,
)

MINUTE = datetime.timedelta(minutes=1)
REPO_ROOT = Path(__file__).resolve().parents[1]


def declared_buffer(case_study: str, label: str) -> str:
    """从仓库自身的 setup.yaml 读取缓冲期。

    不通过 ``_declared_label_buffer`` 读取，因为它会经由 ``get_case_study_dir`` 解析案例研究目录，从而受 ``ML4T_OUTPUT_DIR`` 影响。``test.yml`` 中的每个作业都会将该变量设置到一个没有 ``config/`` 的临时目录，因此如果经过重定向路径，这些断言就会根据输出目录的指向而非案例研究声明内容通过或失败。
    """
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / case_study / "config" / "setup.yaml").read_text()
    )
    labels = setup["labels"]
    if labels.get("primary") == label:
        return str(labels["buffer"])
    return str(labels["variant_buffers"][label])


def _grid(step: datetime.timedelta, n: int) -> pl.Series:
    start = datetime.datetime(2020, 1, 2, 14, 30)
    return pl.Series("timestamp", [start + step * i for i in range(n)])


class TestTheHorizonIsCountedInTheSeriesOwnStep:
    @pytest.mark.parametrize(
        ("buffer", "step_minutes", "expected"),
        [
            # nasdaq100 实际登记的方式：在一分钟网格上生成预测。
            ("5min", 1, 5),
            ("15min", 1, 15),
            ("60min", 1, 60),
            # 相同标签对应的预测也可以降采样到决策网格。
            ("5min", 15, 1),
            ("15min", 15, 1),
            ("60min", 15, 4),
            # 半小时序列上的小时级缓冲期。
            ("1H", 30, 2),
        ],
    )
    def test_the_overlap_follows_the_timestamps(self, buffer, step_minutes, expected):
        dates = _grid(MINUTE * step_minutes, 200)
        assert horizon_in_observations(buffer, dates) == expected

    def test_a_buffer_shorter_than_one_step_still_overlaps_one_observation(self):
        assert horizon_in_observations("5min", _grid(MINUTE * 15, 100)) == 1

    def test_the_name_parse_read_fifteen_minutes_as_fifteen_months(self):
        """复现此修复所替代的缺陷，确保该回退逻辑不会再次接入。"""
        assert _infer_horizon_from_label("fwd_ret_15m") == 315
        assert horizon_in_observations("15min", _grid(MINUTE, 200)) == 15


class TestTheStepIsMeasuredNotAssumed:
    def test_the_modal_gap_wins_over_the_session_break(self):
        """隔夜缺口不是网格中的一步，不得因此扩大间隔。"""
        session = [datetime.datetime(2020, 1, 2, 14, 30) + MINUTE * i for i in range(60)]
        session += [datetime.datetime(2020, 1, 3, 14, 30) + MINUTE * i for i in range(60)]
        assert _observation_step_seconds(pl.Series("timestamp", session)) == 60.0

    def test_repeated_timestamps_are_one_observation(self):
        """横截面中每个实体在每个决策时点各有一行，而非每个时点只有一行。"""
        stamps = _grid(MINUTE * 15, 40).to_list()
        panel = pl.Series("timestamp", [stamp for stamp in stamps for _ in range(50)])
        assert _observation_step_seconds(panel) == 900.0

    @pytest.mark.parametrize(
        "dates",
        [None, pl.Series("timestamp", [1, 2, 3]), pl.Series("timestamp", ["a", "b", "c"])],
    )
    def test_something_that_is_not_a_timestamp_column_resolves_nothing(self, dates):
        assert _observation_step_seconds(dates) is None

    def test_a_series_too_short_to_have_a_step_resolves_nothing(self):
        assert _observation_step_seconds(_grid(MINUTE, 2)) is None


class TestEveryDailyAndSlowerLabelKeepsTheNameParse:
    @pytest.mark.parametrize(
        ("case_study", "label"),
        [
            ("etfs", "fwd_ret_21d"),
            ("cme_futures", "fwd_ret_5d"),
            ("fx_pairs", "fwd_ret_1d"),
            ("sp500_options", "ret_to_expiry"),
            ("us_equities_panel", "fwd_ret_21d"),
            ("us_firm_characteristics", "fwd_ret_1m"),
        ],
    )
    def test_a_declared_buffer_the_calendar_decides_resolves_nothing(self, case_study, label):
        """日、周和月都没有固定时长，因此无法据此进行换算。"""
        buffer = declared_buffer(case_study, label)
        assert horizon_in_observations(buffer, _grid(datetime.timedelta(days=1), 200)) is None

    @pytest.mark.parametrize(
        ("label", "expected"),
        [("fwd_ret_8h", 1), ("fwd_ret_24h", 3), ("fwd_dir_8h", 1)],
    )
    def test_crypto_is_sub_daily_too_and_keeps_the_overlap_it_already_had(self, label, expected):
        """另一个日内频率案例研究：资金费率周期为 8 小时，因此网格也是 8 小时频率。"""
        buffer = declared_buffer("crypto_perps_funding", label)
        grid = _grid(datetime.timedelta(hours=8), 200)
        assert horizon_in_observations(buffer, grid) == expected == _infer_horizon_from_label(label)

    @pytest.mark.parametrize("text", ["21D", "1M", "1W", "", None, "expiry"])
    def test_a_calendar_duration_does_not_parse_to_seconds(self, text):
        assert _duration_seconds(text) is None

    @pytest.mark.parametrize(
        ("text", "expected"), [("15min", 900.0), ("60_minute", 3600.0), ("8H", 28800.0)]
    )
    def test_a_sub_daily_duration_does(self, text, expected):
        assert _duration_seconds(text) == expected


def _panel(step: datetime.timedelta, n_steps: int, n_entities: int = 20) -> pl.DataFrame:
    """合成横截面：每个实体在每个决策时点均有评分。"""
    import numpy as np

    stamps = _grid(step, n_steps).to_list()
    generator = np.random.default_rng(0)
    rows = n_steps * n_entities
    return pl.DataFrame(
        {
            "timestamp": [stamp for stamp in stamps for _ in range(n_entities)],
            "symbol": [f"S{i:02d}" for _ in stamps for i in range(n_entities)],
            "fold_id": [0] * rows,
            "y_true": generator.normal(size=rows),
            "y_score": generator.normal(size=rows),
        }
    )


class TestTheHorizonReachesTheUncertaintyCall:
    """直接检查返回结果，以验证调用连接，而非仅检查源码形式。"""

    def test_a_declared_buffer_sets_the_hac_lag_and_the_bootstrap_block(self):
        panel = _panel(MINUTE, 400)
        declared, _ = compute_prediction_fold_metrics(
            panel, label="fwd_ret_15m", label_buffer="15min"
        )
        assert declared["ic_hac_lag"] == 14
        assert declared["ic_boot_block"] >= 15

    def test_without_the_declaration_the_name_parse_is_what_lands(self):
        panel = _panel(MINUTE, 400)
        parsed, _ = compute_prediction_fold_metrics(panel, label="fwd_ret_15m")
        declared, _ = compute_prediction_fold_metrics(
            panel, label="fwd_ret_15m", label_buffer="15min"
        )
        assert parsed["ic_hac_lag"] > declared["ic_hac_lag"], (
            "the name parse resolves fifteen minutes as fifteen months, so it must "
            "produce the larger bandwidth the declaration corrects"
        )

    def test_the_same_label_on_a_coarser_grid_overlaps_fewer_observations(self):
        fine, _ = compute_prediction_fold_metrics(
            _panel(MINUTE, 400), label="fwd_ret_60m", label_buffer="60min"
        )
        coarse, _ = compute_prediction_fold_metrics(
            _panel(MINUTE * 15, 400), label="fwd_ret_60m", label_buffer="60min"
        )
        assert fine["ic_hac_lag"] == 59
        assert coarse["ic_hac_lag"] < fine["ic_hac_lag"]
