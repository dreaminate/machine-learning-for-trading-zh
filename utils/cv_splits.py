"""案例研究流水线的交叉验证区间生成工具。

本模块读取 ``setup.yaml`` 的 ``evaluation`` 配置，并委托 ml4t-diagnostic 的
``WalkForwardCV`` 生成 walk-forward 日期边界。第 11 章及后续所有案例的 CV
splits 均以此处为唯一权威来源。

用法：
    from utils.cv_splits import generate_cv_splits, load_evaluation_config, make_walk_forward_config

    # 按日期边界划分 splits
    splits = generate_cv_splits(dataset, case_study_id="etfs", label_buffer="21D")
    for split in splits:
        train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
        val_mask   = (df[date_col] >= split["val_start"])   & (df[date_col] <= split["val_end"])

    # 供库集成使用的 WalkForwardConfig
    config = make_walk_forward_config("etfs", label_horizon="21D")

设计约定：
    - fold 生成委托给 ml4t-diagnostic 的 WalkForwardCV；
    - 使用 NYSE、CME 等交易日历感知的划分，替代有缺陷的 ppd 算术；
    - 基于唯一日期运行，能够正确处理面板数据；
    - 使用 rolling 训练窗口，并遵守配置中的 train_size；
    - 从 holdout 边界向前回溯；
    - label_buffer 在调用时提供，因为它取决于标签，而非固定配置。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.artifact_specs import resolve_market_semantics
from utils.paths import get_case_study_dir

if TYPE_CHECKING:
    from ml4t.diagnostic.splitters.config import WalkForwardConfig


# ---------------------------------------------------------------------------
# 日历名称映射：setup.yaml 到 pandas_market_calendars 交易所名称
# ---------------------------------------------------------------------------
_CALENDAR_MAP: dict[str, str | None] = {
    "NYSE": "NYSE",
    "CME": "CME_Equity",
    "FX": "CME_FX",
    "crypto": None,  # 24/7 交易，不使用交易所日历
}


def _map_calendar_id(calendar: str | None) -> str | None:
    """将 setup.yaml 日历名称映射为 pandas_market_calendars 交易所名称。

    对 24/7 市场（crypto）返回 None，以关闭交易日历感知划分。未知名称原样传递；
    若名称无效，库会显式报错。
    """
    if calendar is None:
        return None
    return _CALENDAR_MAP.get(calendar, calendar)


def _normalize_duration(s: str) -> str:
    """移除 ISO 8601 前缀 P/PT，并统一单位别名。

    示例：P5Y 转为 5Y，P1Y 转为 1Y，PT8H 转为 8h，21D 保持不变。
    """
    s = re.sub(r"^P?T?", "", s)
    s = re.sub(r"(\d+)H$", r"\1h", s)
    s = re.sub(r"(\d+)T$", r"\1min", s)
    return s


def _normalize_label_buffer(s: str) -> str:
    """统一 label buffer，使其兼容 pd.Timedelta。

    移除 ISO 前缀、统一单位，并将月频 duration 换算为天数，因为 pd.Timedelta
    将 ``'M'`` 视为含义不明确。
    """
    s = _normalize_duration(s)
    m = re.match(r"^(\d+)M$", s)
    if m:
        return f"{int(m.group(1)) * 30}D"
    return s


def load_evaluation_config(case_study_id: str) -> dict[str, Any]:
    """读取 setup.yaml 的 evaluation 配置。

    参数
    ----------
    case_study_id : str
        案例标识，例如 ``"etfs"``、``"crypto_perps_funding"``。

    返回
    -------
    dict
        包含 n_splits、train_size、val_size、holdout_start、holdout_end、
        calendar 的评估配置。
    """
    import os

    setup_path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    setup: dict[str, Any] = {}
    if setup_path.exists():
        with open(setup_path) as f:
            setup = yaml.safe_load(f) or {}
    if "evaluation" not in setup:
        # 在 ML4T_OUTPUT_DIR 隔离模式下，重定向后的 setup.yaml 可能不存在或缺少
        # 人工维护的配置段；此时回退到源文件。
        test_output = os.environ.get("ML4T_OUTPUT_DIR")
        if test_output:
            from utils import CASE_STUDIES_DIR

            source_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
            if source_path.exists():
                with open(source_path) as f:
                    setup = yaml.safe_load(f) or {}
    if "evaluation" not in setup:
        raise KeyError(
            f"No 'evaluation' section in {setup_path}. "
            f"Expected keys: n_splits, train_size, val_size, holdout_start, holdout_end, calendar."
        )
    evaluation = dict(setup["evaluation"])
    market_semantics = resolve_market_semantics(case_study_id, setup)
    if market_semantics.get("calendar") and not evaluation.get("calendar"):
        evaluation["calendar"] = market_semantics["calendar"]
    return evaluation


def make_walk_forward_config(
    case_study_id: str,
    label_horizon: str = "0D",
    date_col: str = "timestamp",
) -> WalkForwardConfig:
    """根据案例 setup.yaml 构建 WalkForwardConfig。

    该函数将 setup.yaml 的 evaluation 配置桥接到 ml4t-diagnostic 的
    WalkForwardConfig，并使用其内置别名，如 val_size 到 test_size、
    holdout_start 到 test_start。

    参数
    ----------
    case_study_id : str
        案例标识，例如 ``"etfs"``。
    label_horizon : str, default "0D"
        以 duration 字符串表示的标签 buffer，例如 fwd_ret_21d 对应 ``"21D"``。
    date_col : str, default "timestamp"
        数据集 timestamp 字段名。

    返回
    -------
    WalkForwardConfig
        已按案例 walk-forward 协议配置的对象。
    """
    from ml4t.diagnostic.splitters import WalkForwardConfig

    eval_config = load_evaluation_config(case_study_id)
    calendar_id = _map_calendar_id(eval_config.get("calendar"))

    # 使用交易日历且 buffer 单位为 D 时，以整数交易日传入
    normalized_horizon: int | str = _normalize_label_buffer(label_horizon)
    if calendar_id is not None and isinstance(normalized_horizon, str):
        d_match = re.match(r"^(\d+)D$", normalized_horizon)
        if d_match:
            normalized_horizon = int(d_match.group(1))

    return WalkForwardConfig(
        n_splits=eval_config["n_splits"],
        train_size=_normalize_duration(str(eval_config["train_size"])),
        val_size=_normalize_duration(str(eval_config["val_size"])),
        holdout_start=eval_config.get("holdout_start"),
        holdout_end=eval_config.get("holdout_end"),
        label_horizon=normalized_horizon,
        calendar_id=calendar_id,
        timestamp_col=date_col,
        fold_direction="backward",
    )


def make_wf_config(
    case_study_id: str,
    label_horizon: str = "0D",
    date_col: str = "timestamp",
) -> WalkForwardConfig:
    """``make_walk_forward_config`` 的向后兼容别名。"""
    return make_walk_forward_config(
        case_study_id=case_study_id,
        label_horizon=label_horizon,
        date_col=date_col,
    )


def generate_cv_splits(
    dataset: pl.DataFrame | pd.DataFrame,
    case_study_id: str | None = None,
    setup_path: Path | None = None,
    label_buffer: str = "0D",
    date_col: str = "timestamp",
    *,
    cv_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """根据评估配置生成 walk-forward 日期 splits。

    委托 ml4t-diagnostic 的 ``WalkForwardCV`` 生成考虑交易日历的 folds，并通过
    ``case_study_id`` 或 ``setup_path`` 读取 ``setup.yaml`` 的 ``evaluation`` 配置。

    参数
    ----------
    dataset : pl.DataFrame or pd.DataFrame
        含日期或 timestamp 字段的数据集。函数只提取唯一 timestamp，不需要完整
        面板记录。
    case_study_id : str, optional
        案例标识，用于定位 setup.yaml。
    setup_path : Path, optional
        setup.yaml 的显式路径，优先于 case_study_id。
    label_buffer : str, default "0D"
        train_end 与 val_start 之间按标签 horizon 设置的间隔，由当前训练标签决定，
        例如 fwd_ret_21d 对应 ``"21D"``。
    date_col : str, default "timestamp"
        日期或 timestamp 字段名。
    cv_config : dict, optional
        直接传入 cv_config 字典，例如来自 cv_config.json。提供后忽略
        case_study_id 与 setup_path。

    返回
    -------
    list[dict]
        split 字典列表，每项包含 ``fold``、``train_start``、``train_end``、
        ``val_start``、``val_end``。
    """
    from ml4t.diagnostic.splitters import WalkForwardCV
    from ml4t.diagnostic.splitters.config import WalkForwardConfig as LibWalkForwardConfig

    # 兼容旧路径：预先计算的显式 splits
    if cv_config is not None and "splits" in cv_config:
        return cv_config["splits"]

    # 统一 label buffer：移除 ISO 前缀，并将 M 换算为天数
    label_buffer = _normalize_label_buffer(label_buffer)

    # 加载评估配置
    if cv_config is not None:
        # 兼容旧版 cv_config 字典
        test_size_key = "val_size" if "val_size" in cv_config else "test_size"
        holdout_start_key = "holdout_start" if "holdout_start" in cv_config else "test_start"
        holdout_end_key = "holdout_end" if "holdout_end" in cv_config else "test_end"
        eval_config = {
            "n_splits": cv_config["n_splits"],
            "train_size": str(cv_config["train_size"]),
            "val_size": str(cv_config[test_size_key]),
            "holdout_start": cv_config.get(holdout_start_key),
            "holdout_end": cv_config.get(holdout_end_key),
            "calendar": cv_config.get("calendar"),
        }
    elif setup_path is not None:
        with open(setup_path) as f:
            setup = yaml.safe_load(f)
        eval_config = dict(setup["evaluation"])
    elif case_study_id is not None:
        eval_config = load_evaluation_config(case_study_id)
    else:
        raise ValueError("Provide either case_study_id, setup_path, or cv_config")

    # 将日历名称映射为库使用的交易所名称
    calendar_id = _map_calendar_id(eval_config.get("calendar"))

    # 使用交易日历且 buffer 单位为 D 时，将 label_horizon 作为整数传入，使库按
    # 交易日而非日历日解释。这样可修复 buffer 偏短问题：若将 "21D" 解释为
    # pd.Timedelta("21 days")，实际只有约 15 个交易日，而目标是完整 21 个交易日。
    label_horizon: int | str = label_buffer
    if calendar_id is not None:
        d_match = re.match(r"^(\d+)D$", label_buffer)
        if d_match:
            label_horizon = int(d_match.group(1))

    # 构建 WalkForwardConfig，即库中的 Pydantic model
    config = LibWalkForwardConfig(
        n_splits=eval_config["n_splits"],
        train_size=_normalize_duration(str(eval_config["train_size"])),
        val_size=_normalize_duration(str(eval_config["val_size"])),
        holdout_start=eval_config.get("holdout_start"),
        holdout_end=eval_config.get("holdout_end"),
        label_horizon=label_horizon,
        calendar_id=calendar_id,
        fold_direction="backward",
    )

    # 从数据集中提取已排序的唯一 timestamp
    if isinstance(dataset, pl.DataFrame):
        unique_ts = dataset.select(date_col).unique().sort(date_col).to_series().to_pandas()
    else:
        unique_ts = pd.Series(sorted(dataset[date_col].dropna().unique()))

    if len(unique_ts) == 0:
        raise ValueError("No timestamps found in dataset")

    # 为 splitter 构建带 DatetimeIndex 的单字段 DataFrame
    ts_index = pd.DatetimeIndex(unique_ts)
    input_tz_naive = ts_index.tz is None
    if input_tz_naive:
        ts_index = ts_index.tz_localize("UTC")
    ts_df = pd.DataFrame(
        {"_dummy": np.zeros(len(ts_index), dtype=np.int8)},
        index=ts_index,
    )

    # 创建 rolling window 的 WalkForwardCV，expanding=False
    cv = WalkForwardCV(config=config)
    cv.expanding = False

    # 生成 splits 并提取日期边界；时区感知属性与输入数据保持一致，以便正常比较。
    def _ts(idx):
        t = ts_index[idx]
        return t.tz_localize(None) if input_tz_naive else t

    splits = []
    for fold_i, (train_idx, val_idx) in enumerate(cv.split(ts_df)):
        splits.append(
            {
                "fold": fold_i,
                "train_start": _ts(train_idx[0]),
                "train_end": _ts(train_idx[-1]),
                "val_start": _ts(val_idx[0]),
                "val_end": _ts(val_idx[-1]),
            }
        )

    return splits
