"""测试 ``case_studies.utils.backtest_loaders.warmup_periods_for`` 与
``_calendar_days_per_period``。

这两个辅助函数取代了 5 个案例、16 处调用中重复硬编码的 ``warmup_periods=126``。
测试对应 roborev 清理的 P2.8（review #2510 / #2511）。
"""

from __future__ import annotations

import yaml

from case_studies.utils.backtest_loaders import (
    _calendar_days_per_period,
    _load_case_setup_yaml,
    warmup_periods_for,
)

# 每个案例的预期 warmup 取 ``execution.allocator_lookback`` 与各扫描分配器
# ``vol_window`` / ``lookback`` 覆盖值的最大值。以下预期以当前 setup.yaml 为准；
# 案例调整分配器回看窗口后，应同步更新这里的数值。
_EXPECTED_WARMUP: dict[str, int] = {
    "etfs": 63,
    "crypto_perps_funding": 240,
    "nasdaq100_microstructure": 520,
    "us_equities_panel": 126,  # mvo_ledoit_wolf 的 lookback=126，大于 allocator_lookback=63
    "us_firm_characteristics": 12,
    "fx_pairs": 63,
    "cme_futures": 63,
    "sp500_options": 63,
    "sp500_equity_option_analytics": 126,  # mvo_ledoit_wolf 的 lookback=126
}


def test_warmup_periods_for_matches_setup_yaml() -> None:
    for cs, expected in _EXPECTED_WARMUP.items():
        actual = warmup_periods_for(cs)
        assert actual == expected, (
            f"warmup_periods_for({cs}) = {actual}, expected {expected} "
            f"(max of execution.allocator_lookback + sweep allocator overrides)"
        )


def test_warmup_periods_for_unknown_returns_zero(tmp_path) -> None:
    # 没有 setup.yaml 时默认为 0；随后 load_backtest_prices_for 的无界回退路径会
    # 跳过前缀天数计算。
    assert warmup_periods_for("__nonexistent_cs__") == 0


def test_warmup_periods_for_picks_max_over_overrides(tmp_path, monkeypatch) -> None:
    """逐分配器覆盖值超过 ``allocator_lookback`` 时，辅助函数必须返回该覆盖值，
    不能继续使用案例级默认值。"""
    fake_setup = {
        "execution": {"allocator_lookback": 50},
        "backtest": {
            "sweep": {
                "allocators": [
                    {"name": "equal_weight"},
                    {"name": "iv", "vol_window": 200},
                    {"name": "mvo_lw", "lookback": 100},
                ]
            }
        },
    }
    cs_dir = tmp_path / "fake_cs" / "config"
    cs_dir.mkdir(parents=True)
    (cs_dir / "setup.yaml").write_text(yaml.safe_dump(fake_setup))

    # 清空缓存，确保重新读取合成案例配置
    _load_case_setup_yaml.cache_clear()

    from case_studies.utils.backtest_loaders import warmup_periods_for as wpf
    from utils.paths import get_case_study_dir as orig_get_dir

    def fake_get_dir(cs: str):
        if cs == "fake_cs":
            return tmp_path / "fake_cs"
        return orig_get_dir(cs)

    monkeypatch.setattr("case_studies.utils.backtest_loaders.get_case_study_dir", fake_get_dir)
    _load_case_setup_yaml.cache_clear()
    assert wpf("fake_cs") == 200


def test_calendar_days_per_period_cadence_aware() -> None:
    # NYSE 日频：按 1.5 倍换算，为周末与节假日留出余量
    assert abs(_calendar_days_per_period("fx_pairs") - 1.5) < 1e-9
    assert abs(_calendar_days_per_period("us_equities_panel") - 1.5) < 1e-9
    # 周频：每根 bar 对应 7 个自然日
    assert abs(_calendar_days_per_period("cme_futures") - 7.0) < 1e-9
    assert abs(_calendar_days_per_period("sp500_equity_option_analytics") - 7.0) < 1e-9
    # 8 小时频率：每根 bar 约 0.333 天，即每天 3 根
    assert abs(_calendar_days_per_period("crypto_perps_funding") - 1.0 / 3.0) < 1e-9
    # 15 分钟频率：每根 bar 约 0.054 天，即 1/26 个交易日再乘 1.4 的自然日缓冲
    assert _calendar_days_per_period("nasdaq100_microstructure") < 0.1
    # 月频：每根 bar 约 31 个自然日
    assert abs(_calendar_days_per_period("us_firm_characteristics") - 31.0) < 1e-9


def test_calendar_days_per_period_default_for_unknown_cs() -> None:
    # 缺少 setup.yaml 或 cadence token 不在查找表中时，回退到日频 1.5 倍启发式。
    assert _calendar_days_per_period("__nonexistent_cs__") == 1.5
