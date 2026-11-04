"""无法读取 ``labels.buffer`` 时必须抛出异常，不能将隔离期默认为零。

这里涉及两个缺陷，一个已发布，另一个潜伏未显。``load_protocol`` 会将缓冲字符串末尾截掉一个字符，因此 ``nasdaq100_microstructure`` 的 ``16min`` 无法匹配任何分支；随后流程返回空的保护字典，``_label_horizon_to_iso`` 又将其转换为 ``"P0D"``。该案例研究在训练集与测试集之间完全没有隔离期的情况下运行了滚动前推流程，但没有抛出异常、记录日志或留下其他记录。最初报告中提到的崩溃其实会是更好的结果。

因此，本测试固定两项行为：九个案例研究实际声明的每个缓冲期都保持原有期限；解析器无法读取的任何值都会抛出异常，且错误消息会指出该值、可接受格式和文件。
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from utils.modeling import (
    _label_horizon_guards,
    _label_horizon_to_iso,
    get_cv_config,
    load_protocol,
)

# 每个案例研究声明的缓冲期，以及必须继续生成的隔离期。
# 从 config/setup.yaml 读取；此处若发生变化，就意味着已发布协议变更。
DECLARED = {
    "cme_futures": "P5D",
    "crypto_perps_funding": "PT8H",
    "etfs": "P21D",
    "fx_pairs": "P1D",
    "nasdaq100_microstructure": "PT16M",
    "sp500_equity_option_analytics": "P10D",
    "sp500_options": "P35D",
    "us_equities_panel": "P1D",
    "us_firm_characteristics": "P30D",
}


def _setup(tmp_path: Path, buffer: str) -> Path:
    """写入真实加载器会读取的最小案例研究 setup.yaml。"""
    case = tmp_path / "probe" / "config"
    case.mkdir(parents=True)
    (case / "setup.yaml").write_text(
        textwrap.dedent(f"""
            evaluation:
              n_splits: 3
              train_size: 5Y
              val_size: 1Y
            labels:
              buffer: {buffer}
        """)
    )
    return tmp_path


@pytest.mark.parametrize(("case_study", "embargo"), sorted(DECLARED.items()))
def test_every_declared_buffer_keeps_its_embargo(case_study: str, embargo: str) -> None:
    assert get_cv_config(case_study).embargo_td == embargo
    assert get_cv_config(case_study).label_horizon == embargo


def test_a_minute_word_is_not_sliced_down_to_its_last_character() -> None:
    assert _label_horizon_guards("16min") == {"label_horizon_minutes": 16}
    assert _label_horizon_to_iso(_label_horizon_guards("16min")) == "PT16M"


def test_single_character_units_keep_their_readings() -> None:
    assert _label_horizon_guards("21D") == {"label_horizon_days": 21}
    assert _label_horizon_guards("8H") == {"label_horizon_hours": 8}
    assert _label_horizon_guards("8h") == {"label_horizon_hours": 8}
    assert _label_horizon_guards("60m") == {"label_horizon_minutes": 60}
    assert _label_horizon_guards("15T") == {"label_horizon_minutes": 15}
    # 按 30 天处理一个月；pd.Timedelta 会因 "M" 存在歧义而拒绝该值。
    assert _label_horizon_guards("1M") == {"label_horizon_days": 30}


def test_iso_and_compound_durations_parse_instead_of_vanishing() -> None:
    """这些值在旧解析链中都无法匹配，因此都会导致没有隔离期。"""
    assert _label_horizon_guards("P21D") == {"label_horizon_days": 21}
    assert _label_horizon_guards("PT16M") == {"label_horizon_minutes": 16}
    assert _label_horizon_guards("5W") == {"label_horizon_days": 35}
    assert _label_horizon_guards("2h30min") == {"label_horizon_minutes": 150}


def test_a_zero_buffer_is_the_only_way_to_declare_no_embargo() -> None:
    assert _label_horizon_to_iso(_label_horizon_guards("0D")) == "P0D"


@pytest.mark.parametrize("buffer", ["abc", "", "   ", "21 days or so", "fortnight"])
def test_an_unreadable_buffer_raises_and_names_the_accepted_formats(buffer: str) -> None:
    with pytest.raises(ValueError, match=r"labels\.buffer") as raised:
        _label_horizon_guards(buffer)
    assert "16min" in str(raised.value), "the message has to show a format that works"


def test_a_negative_buffer_raises() -> None:
    with pytest.raises(ValueError, match="cannot run backwards"):
        _label_horizon_guards("-5D")


def test_a_sub_minute_buffer_raises_rather_than_rounding_to_zero() -> None:
    with pytest.raises(ValueError, match="not a whole number of minutes"):
        _label_horizon_guards("30s")


@pytest.mark.parametrize("buffer", ["0.5s", "0.9s", "100ms", "1us"])
def test_a_sub_second_buffer_raises_rather_than_truncating_to_no_embargo(buffer: str) -> None:
    """通过另一条路径产生的静默零值：int() 会将其截断为 0 秒。

    0 秒是整日，因此通过了整日检查并返回 ``P0D``。这与解析器应拒绝的“无隔离期”相同，只是输入值看起来像一个已声明的缓冲期。
    """
    with pytest.raises(ValueError, match="fraction of a second"):
        _label_horizon_guards(buffer)


def test_a_fractional_duration_that_lands_on_a_whole_unit_still_parses() -> None:
    assert _label_horizon_guards("1.5D") == {"label_horizon_hours": 36}
    assert _label_horizon_guards("2.5h") == {"label_horizon_minutes": 150}


def test_guards_with_no_horizon_raise_instead_of_returning_a_zero_embargo() -> None:
    """直接测试静默回退：空字典此前会被解析为 ``"P0D"``。"""
    with pytest.raises(ValueError, match="no label horizon"):
        _label_horizon_to_iso({})


def test_the_end_user_path_raises_and_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """展示实际触发方式：setup.yaml 中声明了一个没有任何代码读取的缓冲期。

    修复前，此流程会返回包含 ``embargo_td="P0D"`` 的配置，且没有任何警告；nasdaq100_microstructure 当时正是这种状态。
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(_setup(tmp_path, "5 fortnights")))
    with pytest.raises(ValueError) as raised:
        get_cv_config("probe")
    message = str(raised.value)
    assert "5 fortnights" in message
    assert "setup.yaml" in message, "the user has to be told which file to edit"


def test_the_end_user_path_reads_a_valid_buffer_the_old_chain_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(_setup(tmp_path, "PT30M")))
    assert get_cv_config("probe").embargo_td == "PT30M"
    assert load_protocol("probe")["leakage_guards"] == {"label_horizon_minutes": 30}
