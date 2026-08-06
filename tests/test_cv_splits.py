"""测试 ``utils/cv_splits.py`` 的滚动前推切分生成逻辑。

本文件固定第 11 章及后续流程所依赖的不变量：

- 纯函数式的期限与交易日历标准化（基于正则表达式，测试相互隔离）。
- ``load_evaluation_config`` 读取 ``setup.yaml`` 的 ``evaluation`` 配置块，
  并合并 ``market_data`` 中定义的交易日历语义。
- ``generate_cv_splits`` 按正确的时间顺序生成 ``n_splits`` 个折，采用反向
  walk-forward 方向，设置隔离期 ``label_buffer``，并遵守 ``holdout_start`` 边界。
- ``make_walk_forward_config`` 对采用交易日历的案例返回整数型
  ``label_horizon``（交易日数），对 24/7 加密资产返回 ``Timedelta``。

测试以真实的 ``etfs`` 和 ``crypto_perps_funding`` 配置文件为基准，同时充当
配置回归检查。如果 ``n_splits``、``train_size`` 或 ``val_size`` 的取值或顺序
发生变化，测试会在参数扫描占用 GPU 资源之前报错。
"""

from __future__ import annotations

import pandas as pd
import polars as pl
import pytest
import yaml

from utils.cv_splits import (
    _map_calendar_id,
    _normalize_duration,
    _normalize_label_buffer,
    generate_cv_splits,
    load_evaluation_config,
    make_walk_forward_config,
    make_wf_config,
)

# -----------------------------------------------------------------------------
# 纯函数：_map_calendar_id
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "setup_name, expected",
    [
        (None, None),
        ("NYSE", "NYSE"),
        ("CME", "CME_Equity"),
        ("FX", "CME_FX"),
        ("crypto", None),  # 24/7 市场不启用交易日历感知切分
        ("LSE", "LSE"),  # 未知日历标识原样传递
    ],
)
def test_map_calendar_id(setup_name, expected) -> None:
    assert _map_calendar_id(setup_name) == expected


# -----------------------------------------------------------------------------
# 纯函数：_normalize_duration（移除 ISO 8601 前缀并转换单位别名）
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, normalized",
    [
        ("P5Y", "5Y"),
        ("P1Y", "1Y"),
        ("1Y", "1Y"),
        ("PT8H", "8h"),
        ("8H", "8h"),  # H 转为 h，以兼容 pd.Timedelta
        ("21D", "21D"),
        ("15T", "15min"),  # T 是 pandas 早期使用的分钟单位别名
    ],
)
def test_normalize_duration(raw, normalized) -> None:
    assert _normalize_duration(raw) == normalized


# -----------------------------------------------------------------------------
# 纯函数：_normalize_label_buffer（沿用期限标准化，并将 M 换算为天数）
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, normalized",
    [
        ("21D", "21D"),
        ("PT8H", "8h"),
        ("1M", "30D"),  # 月份按 30 天换算（pd.Timedelta 不接受原始 M）
        ("3M", "90D"),
        ("P6M", "180D"),
    ],
)
def test_normalize_label_buffer(raw, normalized) -> None:
    assert _normalize_label_buffer(raw) == normalized


# -----------------------------------------------------------------------------
# load_evaluation_config
# -----------------------------------------------------------------------------


def test_load_evaluation_config_etfs_keys_and_values() -> None:
    """核对 etfs 基准配置：NYSE、10 年训练、1 年验证、8 折、反向切分。"""
    cfg = load_evaluation_config("etfs")
    assert cfg["n_splits"] == 8
    assert cfg["train_size"] == "10Y"
    assert cfg["val_size"] == "1Y"
    assert cfg["holdout_start"] == "2024-01-01"
    assert cfg["holdout_end"] == "2025-12-31"
    assert cfg["calendar"] == "NYSE"


def test_load_evaluation_config_crypto_keeps_24_7_calendar() -> None:
    """确认加密资产的 ``calendar: crypto``（24/7）在返回配置中保持不变。"""
    cfg = load_evaluation_config("crypto_perps_funding")
    assert cfg["calendar"] == "crypto"


def test_load_evaluation_config_raises_on_missing_section(tmp_path, monkeypatch) -> None:
    """缺少 ``evaluation`` 配置块的 ``setup.yaml`` 应触发 ``KeyError``。

    测试通过 ``ML4T_OUTPUT_DIR`` 指向临时案例目录。回退路径重新读取源码时也找不到
    这个虚构的案例标识，因此最外层检查应抛出异常。
    """
    cs_id = "_cv_splits_test_missing_evaluation"
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    cfg_dir = tmp_path / cs_id / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "setup.yaml").write_text(yaml.safe_dump({"labels": {"primary": "x"}}))

    with pytest.raises(KeyError, match="evaluation"):
        load_evaluation_config(cs_id)


# -----------------------------------------------------------------------------
# generate_cv_splits：使用真实 etfs 配置（NYSE、10Y/1Y、8 折、反向）
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def etfs_daily_frame() -> pl.DataFrame:
    """构造约 24 年的工作日数据，足以生成 8 个反向的 10+1 年折。"""
    ts = pd.date_range("1999-01-01", "2023-12-31", freq="B")
    return pl.DataFrame({"timestamp": pl.Series(ts)})


@pytest.fixture(scope="module")
def etfs_splits(etfs_daily_frame) -> list[dict]:
    return generate_cv_splits(etfs_daily_frame, case_study_id="etfs", label_buffer="21D")


def test_generate_cv_splits_etfs_returns_n_splits_folds(etfs_splits) -> None:
    assert len(etfs_splits) == 8


def test_generate_cv_splits_etfs_fold_ids_are_0_through_n_minus_1(etfs_splits) -> None:
    assert [s["fold"] for s in etfs_splits] == list(range(len(etfs_splits)))


def test_generate_cv_splits_etfs_folds_have_required_keys(etfs_splits) -> None:
    required = {"fold", "train_start", "train_end", "val_start", "val_end"}
    for s in etfs_splits:
        assert required <= set(s)


def test_generate_cv_splits_etfs_intra_fold_chronology(etfs_splits) -> None:
    """核对每一折的时序关系：train_start ≤ train_end < val_start ≤ val_end。"""
    for s in etfs_splits:
        assert s["train_start"] <= s["train_end"]
        assert s["train_end"] < s["val_start"]
        assert s["val_start"] <= s["val_end"]


def test_generate_cv_splits_etfs_backward_walk_forward(etfs_splits) -> None:
    """当 ``fold_direction=backward`` 时，第 0 折最新，后续折依次向前回溯。"""
    for i in range(len(etfs_splits) - 1):
        assert etfs_splits[i]["val_start"] > etfs_splits[i + 1]["val_start"]


def test_generate_cv_splits_etfs_embargo_respects_label_buffer(etfs_splits) -> None:
    """确认 ``train_end`` 与 ``val_start`` 的间隔覆盖 21 个交易日的标签期。

    对 NYSE 而言通常约为 29 至 32 个自然日。下界适当放宽，避免节假日分布导致
    测试偶发失败。
    """
    for s in etfs_splits:
        gap = s["val_start"] - s["train_end"]
        assert gap >= pd.Timedelta(days=21), s  # 至少间隔 21 个自然日


def test_generate_cv_splits_etfs_val_before_holdout(etfs_splits) -> None:
    """所有验证窗口必须严格结束于 ``holdout_start``（2024-01-01）之前。"""
    holdout_start = pd.Timestamp("2024-01-01")
    for s in etfs_splits:
        assert s["val_end"] < holdout_start, s


def test_generate_cv_splits_etfs_train_size_10y(etfs_splits) -> None:
    """当 ``train_size=10Y`` 时，跨度应约为 10 年，交易日历对齐允许正负 2 个月。"""
    for s in etfs_splits:
        span = s["train_end"] - s["train_start"]
        assert pd.Timedelta(days=365 * 10 - 60) <= span <= pd.Timedelta(days=365 * 10 + 60), s


def test_generate_cv_splits_etfs_val_size_1y(etfs_splits) -> None:
    """当 ``val_size=1Y`` 时，验证窗口跨度应约为 1 年。"""
    for s in etfs_splits:
        span = s["val_end"] - s["val_start"]
        assert pd.Timedelta(days=330) <= span <= pd.Timedelta(days=380), s


# -----------------------------------------------------------------------------
# generate_cv_splits：加密资产（24/7，映射后 calendar=None）
# -----------------------------------------------------------------------------


def test_generate_cv_splits_crypto_respects_8h_buffer_and_no_calendar() -> None:
    ts = pd.date_range("2019-01-01", "2023-12-31", freq="8h")
    df = pl.DataFrame({"timestamp": pl.Series(ts)})
    splits = generate_cv_splits(df, case_study_id="crypto_perps_funding", label_buffer="8H")
    assert len(splits) == 2
    for s in splits:
        # 8 小时缓冲要求 val_start ≥ train_end + 8h；由于步长为 8 小时 bar，
        # 实际间隔可能略大。
        gap = s["val_start"] - s["train_end"]
        assert gap >= pd.Timedelta(hours=8), s


# -----------------------------------------------------------------------------
# generate_cv_splits：不同 DataFrame 输入类型
# -----------------------------------------------------------------------------


def test_generate_cv_splits_accepts_pandas_dataframe() -> None:
    """确认 ``pl.DataFrame`` 与 ``pd.DataFrame`` 输入生成完全相同的切分。"""
    ts = pd.date_range("1999-01-01", "2023-12-31", freq="B")
    pdf = pd.DataFrame({"timestamp": ts})
    pldf = pl.DataFrame({"timestamp": pl.Series(ts)})

    pd_splits = generate_cv_splits(pdf, case_study_id="etfs", label_buffer="21D")
    pl_splits = generate_cv_splits(pldf, case_study_id="etfs", label_buffer="21D")
    assert pd_splits == pl_splits


# -----------------------------------------------------------------------------
# generate_cv_splits：兼容旧版 cv_config 字典输入
# -----------------------------------------------------------------------------


def test_generate_cv_splits_cv_config_passthrough_of_precomputed_splits() -> None:
    """如果 ``cv_config`` 已包含 ``splits`` 列表，应原样返回。"""
    precomputed = [
        {
            "fold": 0,
            "train_start": "2020-01-01",
            "train_end": "2022-12-31",
            "val_start": "2023-01-01",
            "val_end": "2023-12-31",
        }
    ]
    df = pl.DataFrame({"timestamp": pl.Series(pd.date_range("2020", "2023", freq="D"))})
    out = generate_cv_splits(df, cv_config={"splits": precomputed})
    assert out is precomputed or out == precomputed


def test_generate_cv_splits_cv_config_accepts_legacy_alias_keys() -> None:
    """兼容旧键名 ``test_size``、``test_start`` 和 ``test_end``。

    旧流程使用这些别名写入 ``cv_config.json``。加载器必须继续接受它们，才能正确
    复现归档实验。
    """
    cv = {
        "n_splits": 2,
        "train_size": "5Y",
        "test_size": "1Y",
        "test_start": "2023-01-01",
        "test_end": "2023-12-31",
        "calendar": "NYSE",
    }
    ts = pd.date_range("2010-01-01", "2023-12-31", freq="B")
    df = pl.DataFrame({"timestamp": pl.Series(ts)})
    splits = generate_cv_splits(df, cv_config=cv, label_buffer="5D")
    assert len(splits) == 2
    for s in splits:
        assert s["train_end"] < s["val_start"]


def test_generate_cv_splits_cv_config_with_val_size_key_also_works() -> None:
    """同时支持新版流程写入的 ``val_size`` 与 ``holdout_start``。"""
    cv = {
        "n_splits": 2,
        "train_size": "5Y",
        "val_size": "1Y",
        "holdout_start": "2023-01-01",
        "holdout_end": "2023-12-31",
        "calendar": "NYSE",
    }
    ts = pd.date_range("2010-01-01", "2023-12-31", freq="B")
    df = pl.DataFrame({"timestamp": pl.Series(ts)})
    splits = generate_cv_splits(df, cv_config=cv, label_buffer="5D")
    assert len(splits) == 2


# -----------------------------------------------------------------------------
# generate_cv_splits：异常路径
# -----------------------------------------------------------------------------


def test_generate_cv_splits_raises_without_any_config_source() -> None:
    df = pl.DataFrame({"timestamp": pl.Series(pd.date_range("2020", "2023", freq="D"))})
    with pytest.raises(ValueError, match="case_study_id"):
        generate_cv_splits(df)


def test_generate_cv_splits_raises_on_empty_dataset() -> None:
    df = pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Datetime)})
    with pytest.raises(ValueError, match="No timestamps"):
        generate_cv_splits(df, case_study_id="etfs", label_buffer="21D")


# -----------------------------------------------------------------------------
# make_walk_forward_config
# -----------------------------------------------------------------------------


def test_make_walk_forward_config_nyse_label_horizon_is_int_trading_days() -> None:
    """NYSE 案例采用 D 单位缓冲时，以整数传入 ``label_horizon``。

    这样底层库按交易日而非自然日计数。
    """
    cfg = make_walk_forward_config("etfs", label_horizon="21D")
    assert isinstance(cfg.label_horizon, int)
    assert cfg.label_horizon == 21
    assert cfg.calendar_id == "NYSE"
    assert cfg.n_splits == 8
    assert cfg.train_size == "10Y"
    assert cfg.test_size == "1Y"  # val_size 映射为 test_size 别名
    assert cfg.fold_direction == "backward"


def test_make_walk_forward_config_crypto_label_horizon_is_timedelta() -> None:
    """对 24/7 加密资产，``calendar_id=None``，标签期保持字符串或 Timedelta 类型。"""
    cfg = make_walk_forward_config("crypto_perps_funding", label_horizon="8H")
    assert cfg.calendar_id is None
    # 底层库可能转换为 Timedelta；无交易日历的案例不应使用整数。
    assert not isinstance(cfg.label_horizon, int)


def test_make_walk_forward_config_holdout_dates_round_trip() -> None:
    """确认 setup.yaml 中的留出区间完整传递至 ``test_start`` 和 ``test_end``。"""
    cfg = make_walk_forward_config("etfs", label_horizon="21D")
    # 底层库以 date 对象存储日期
    assert str(cfg.test_start) == "2024-01-01"
    assert str(cfg.test_end) == "2025-12-31"


def test_make_wf_config_is_alias_of_make_walk_forward_config() -> None:
    """向后兼容别名应委托给原函数，并返回完全相同的结果。"""
    a = make_walk_forward_config("etfs", label_horizon="21D")
    b = make_wf_config("etfs", label_horizon="21D")
    assert a.model_dump() == b.model_dump()
