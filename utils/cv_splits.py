"""案例研究流水线的交叉验证区间生成工具。

本模块读取 ``setup.yaml`` 的 ``evaluation`` 配置，并委托 ml4t-diagnostic 的
``WalkForwardCV`` 生成滚动前推日期边界。第 11 章及后续所有案例的交叉验证划分
均以此处为唯一权威来源。

用法：
    from utils.cv_splits import generate_cv_splits, load_evaluation_config, make_walk_forward_config

    # 按日期边界划分
    splits = generate_cv_splits(dataset, case_study_id="etfs", label_buffer="21D")
    for split in splits:
        train_mask = (df[date_col] >= split["train_start"]) & (df[date_col] <= split["train_end"])
        val_mask   = (df[date_col] >= split["val_start"])   & (df[date_col] <= split["val_end"])

    # 供库集成使用的 WalkForwardConfig
    config = make_walk_forward_config("etfs", label_horizon="21D")

设计约定：
    - 各折生成委托给 ml4t-diagnostic 的 WalkForwardCV；
    - 使用 NYSE、CME 等交易日历感知的划分，替代有缺陷的 ppd 算术；
    - 基于唯一日期运行，能够正确处理面板数据；
    - 使用滚动训练窗口，并遵守配置中的 train_size；
    - 从留出集边界向前回溯；
    - label_buffer 在调用时提供，因为它取决于标签，而非固定配置。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.artifact_specs import (
    DEFAULT_LABEL_BUFFER_UNIT,
    LABEL_BUFFER_UNITS,
    resolve_market_semantics,
)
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

    对 24/7 市场（加密资产）返回 None，以关闭交易日历感知划分。未知名称原样传递；
    若名称无效，库会显式报错。
    """
    if calendar is None:
        return None
    return _CALENDAR_MAP.get(calendar, calendar)


def _normalize_duration(s: str) -> str:
    """移除 ISO 8601 前缀 P/PT，并统一单位别名。

    示例：P5Y → 5YE、P1Y → 1YE、PT8H → 8h、21D → 21D（不变）。
    """
    s = re.sub(r"^P?T?", "", s)
    s = re.sub(r"(\d+)H$", r"\1h", s)
    s = re.sub(r"(\d+)T$", r"\1min", s)
    s = re.sub(r"(\d+)Y$", r"\1YE", s)
    return s


def normalize_label_buffer(s: str) -> str:
    """规范化标签缓冲，使其兼容 pd.Timedelta。

    移除 ISO 前缀、统一单位，并将以月为单位的时长换算为天数，因为 pd.Timedelta
    将 ``'M'`` 视为含义不明确。
    """
    s = _normalize_duration(s)
    m = re.match(r"^(\d+)M$", s)
    if m:
        return f"{int(m.group(1)) * 30}D"
    return s


def _horizon_for_config(
    normalized_buffer: str,
    *,
    calendar_id: str | None,
    buffer_unit: str,
) -> int | str:
    """将规范化缓冲转换为划分器应采用的计数形式。

    ``D`` 缓冲以 ``int`` 传入，使库按**交易时段**计数，这适用于按交易时段排列的面板：
    若将 "21D" 解释为 ``pd.Timedelta("21 days")``，只相当于约 15 个交易时段，
    留出集边界缓冲不足就会造成泄露。但对按日历确定的期限，例如 ``sp500_options``
    距期权到期的 35 天，这种解释不适用；按 35 个交易时段计数会多剔除约两周。

    时长本身无法说明采用哪种口径，因此由标签通过
    ``utils.artifact_specs.resolve_label_buffer_unit`` 声明。
    没有交易日历时，也就没有可计数的交易时段，只能按时长解释。
    """
    if buffer_unit not in LABEL_BUFFER_UNITS:
        raise ValueError(f"buffer_unit is {buffer_unit!r}, not one of {list(LABEL_BUFFER_UNITS)}")
    if buffer_unit != "sessions" or calendar_id is None:
        return normalized_buffer
    d_match = re.match(r"^(\d+)D$", normalized_buffer)
    return int(d_match.group(1)) if d_match else normalized_buffer


def _purge_holdout_touching_validation(
    val_idx: np.ndarray,
    timestamps: pd.DatetimeIndex,
    *,
    holdout_start: str | None,
    outcome_horizon: str,
    calendar_id: str | None,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
) -> np.ndarray:
    """排除标签终点触及留出集的验证信号。

    ``buffer_unit`` 决定如何解释 ``outcome_horizon``，与确定各折边界时相同：
    从边界的位置向前计数交易时段，或从边界日期本身减去日历时长。
    若把按日历确定的期限读作交易时段，剔除范围会超过标签实际覆盖范围。
    """
    if not holdout_start or outcome_horizon in {"", "0D", "0H"}:
        return val_idx

    boundary = pd.Timestamp(holdout_start)
    if timestamps.tz is not None:
        boundary = (
            boundary.tz_localize(timestamps.tz)
            if boundary.tzinfo is None
            else boundary.tz_convert(timestamps.tz)
        )
    elif boundary.tzinfo is not None:
        boundary = boundary.tz_localize(None)

    trading_day_match = re.fullmatch(r"(\d+)D", outcome_horizon)
    if calendar_id is not None and trading_day_match and buffer_unit == "sessions":
        horizon = int(trading_day_match.group(1))
        holdout_pos = int(timestamps.searchsorted(boundary, side="left"))
        return val_idx[val_idx < holdout_pos - horizon]

    cutoff = boundary - pd.Timedelta(outcome_horizon)
    return val_idx[timestamps[val_idx] < cutoff]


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
    *,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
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
        以时长字符串表示的标签缓冲，例如 fwd_ret_21d 对应 ``"21D"``。
    date_col : str, default "timestamp"
        数据集时间戳列名。

    返回
    -------
    WalkForwardConfig
        已按案例滚动前推协议配置的对象。
    """
    from ml4t.diagnostic.splitters import WalkForwardConfig

    eval_config = load_evaluation_config(case_study_id)
    calendar_id = _map_calendar_id(eval_config.get("calendar"))
    normalized_horizon = _horizon_for_config(
        normalize_label_buffer(label_horizon), calendar_id=calendar_id, buffer_unit=buffer_unit
    )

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
    *,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
) -> WalkForwardConfig:
    """``make_walk_forward_config`` 的向后兼容别名。"""
    return make_walk_forward_config(
        case_study_id=case_study_id,
        label_horizon=label_horizon,
        date_col=date_col,
        buffer_unit=buffer_unit,
    )


def generate_cv_splits(
    dataset: pl.DataFrame | pd.DataFrame,
    case_study_id: str | None = None,
    setup_path: Path | None = None,
    label_buffer: str = "0D",
    outcome_horizon: str | None = None,
    date_col: str = "timestamp",
    *,
    buffer_unit: str = DEFAULT_LABEL_BUFFER_UNIT,
    cv_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """根据评估配置生成滚动前推日期划分。

    委托 ml4t-diagnostic 的 ``WalkForwardCV`` 生成考虑交易日历的各折，并通过
    ``case_study_id`` 或 ``setup_path`` 读取 ``setup.yaml`` 的 ``evaluation`` 配置。

    参数
    ----------
    dataset : pl.DataFrame or pd.DataFrame
        含日期或时间戳列的数据集。函数只提取唯一时间戳，不需要完整
        面板记录。
    case_study_id : str, optional
        案例标识，用于定位 setup.yaml。
    setup_path : Path, optional
        setup.yaml 的显式路径，优先于 case_study_id。
    label_buffer : str, default "0D"
        train_end 与 val_start 之间按标签期限设置的间隔。
        由训练使用的标签确定，例如 fwd_ret_21d 对应 "21D"。
    outcome_horizon : str, optional
        用于在留出集之前封闭验证集的前瞻结果期限。
        它可能短于刻意采用的保守训练—验证缓冲。
    date_col : str, default "timestamp"
        日期或 timestamp 字段名。
    cv_config : dict, optional
        直接传入 cv_config 字典，例如来自 cv_config.json。提供后忽略
        case_study_id 与 setup_path。

    返回
    -------
    list[dict]
        各划分字典包含 ``fold``、``train_start``、``train_end``、
        ``val_start``、``val_end``，**按从旧到新排序**。
        第 0 折在最早窗口上验证，并具有最早的 ``train_start``；最后一项是最新一折。
        返回列表前会断言其顺序，避免顺序无提示地变化。

        只有确实需要这一顺序中的位置时，才按下标访问。
        若需要“最新一折”或“留出集之前的全部可用历史”，应调用
        :func:`most_recent_split` 和 :func:`earliest_train_start`。
        它们读取边界而非位置，无论列表顺序如何都正确，顺序变化时其行为并未改变。
    """
    from ml4t.diagnostic.splitters import WalkForwardCV
    from ml4t.diagnostic.splitters.config import WalkForwardConfig as LibWalkForwardConfig

    # 旧路径：预计算的显式划分。它与生成的划分遵守相同约定，
    # 因为调用方无法区分列表来自哪条路径，对第 0 折的理解也相同。
    if cv_config is not None and "splits" in cv_config:
        precomputed = cv_config["splits"]
        _assert_chronological(precomputed, source="the precomputed splits in cv_config")
        return precomputed

    # 规范化标签缓冲，移除 ISO 前缀并将 M 换算为天数
    label_buffer = normalize_label_buffer(label_buffer)
    outcome_horizon = normalize_label_buffer(outcome_horizon or label_buffer)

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
            "step_size": cv_config.get("step_size"),
            "expanding": bool(cv_config.get("expanding", False)),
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

    # 对配置了交易日历的 D 单位缓冲，将 label_horizon 以 int 传入，
    # 使库按交易日而非日历日解释。这修复了缓冲不足的问题：
    # "21D" → pd.Timedelta("21 days") → 约 15 个交易日，而预期是 21 个交易日。
    label_horizon = _horizon_for_config(
        label_buffer, calendar_id=calendar_id, buffer_unit=buffer_unit
    )

    # 构建 WalkForwardConfig，即库中的 Pydantic 模型
    config = LibWalkForwardConfig(
        n_splits=eval_config["n_splits"],
        train_size=_normalize_duration(str(eval_config["train_size"])),
        val_size=_normalize_duration(str(eval_config["val_size"])),
        holdout_start=eval_config.get("holdout_start"),
        holdout_end=eval_config.get("holdout_end"),
        label_horizon=label_horizon,
        calendar_id=calendar_id,
        fold_direction="backward",
        step_size=eval_config.get("step_size"),
    )

    # 从数据集中提取已排序的唯一时间戳
    if isinstance(dataset, pl.DataFrame):
        unique_ts = dataset.select(date_col).unique().sort(date_col).to_series().to_pandas()
    else:
        unique_ts = pd.Series(sorted(dataset[date_col].dropna().unique()))

    if len(unique_ts) == 0:
        raise ValueError("No timestamps found in dataset")

    # 为划分器构建带 DatetimeIndex 的单列 DataFrame
    ts_index = pd.DatetimeIndex(unique_ts)
    input_tz_naive = ts_index.tz is None
    if input_tz_naive:
        ts_index = ts_index.tz_localize("UTC")
    ts_df = pd.DataFrame(
        {"_dummy": np.zeros(len(ts_index), dtype=np.int8)},
        index=ts_index,
    )

    # 根据已解析的滚动或扩展窗口行为创建 WalkForwardCV。
    cv = WalkForwardCV(config=config)
    cv.expanding = bool(eval_config.get("expanding", False))

    # 生成划分并提取日期边界；时区感知属性与输入数据保持一致，以便正常比较。
    def _ts(idx):
        t = ts_index[idx]
        return t.tz_localize(None) if input_tz_naive else t

    splits = []
    for fold_i, (train_idx, val_idx) in enumerate(cv.split(ts_df)):
        val_idx = _purge_holdout_touching_validation(
            val_idx,
            ts_index,
            holdout_start=eval_config.get("holdout_start"),
            outcome_horizon=outcome_horizon,
            calendar_id=calendar_id,
            buffer_unit=buffer_unit,
        )
        if len(val_idx) == 0:
            raise ValueError(
                f"Fold {fold_i} has no validation timestamps after purging labels that "
                "touch the holdout boundary"
            )
        splits.append(
            {
                "fold": fold_i,
                "train_start": _ts(train_idx[0]),
                "train_end": _ts(train_idx[-1]),
                "val_start": _ts(val_idx[0]),
                "val_end": _ts(val_idx[-1]),
            }
        )

    _assert_chronological(splits)
    return splits


def _assert_chronological(
    splits: list[dict[str, Any]],
    source: str = "generate_cv_splits",
) -> None:
    """各折未按从旧到新排列时使检查失败。

    ``ml4t-diagnostic`` 0.1.4 从留出测试边界向前构建验证窗口，
    然后按时间顺序输出完整各折，因此第 0 折在最早窗口上验证，折 ID 随时间递增。
    此前所有版本都按相反顺序输出相同窗口。约四十个调用点依赖这一顺序：
    有些按下标访问，有些将折 ID 写入产物，供后续阶段按 ID 读取。
    如果库再次颠倒顺序，这些调用仍能运行，含义却会无提示地反转；这里将其转为立即失败。

    此检查也适用于带显式划分的 ``cv_config``。调用方无法区分列表来自哪条路径；
    若存储的各折仍按从新到旧排列，就会将折 ID 0 分配给最新窗口，
    而通过生成路径构建的各折现在把 0 分配给最早窗口，两种含义会在连接操作中相遇。
    两份已提交配置包含预计算划分，在 2026-09-07 之前，这里对它们的命名顺序相反。
    两者现在均按从旧到新排列，也都与各自案例登记的结果一致：
    ``us_firm_characteristics/config/cv_config.json`` 在 #791 中重新编号，
    该改动重新运行了案例，而非迁移已有记录。
    ``fx_pairs/config/cv_config.json`` 原本按从新到旧排列，第 0 折从 2023-01-03 开始验证，
    一直到第 7 折的 2016-01-05；在 #1073 重新编号之前，它会被这里拒绝。
    后者无需重新运行：148 份已登记训练规格本就由 0.1.4 的生成器写入，ID 已按升序排列。
    因此已提交文件是过时记录，而非输入；没有 Notebook 读取它，因为
    ``generate_cv_splits`` 只对显式传入 ``cv_config=`` 的调用方采用预计算路径。
    ``us_equities_panel`` 的配置完全不含 ``splits`` 列表，走生成路径，因此不涉及这个问题。

    ``tests/test_cv_splits.py`` 直接对已提交文件断言上述状态，使这一要求可以执行，
    而非像这段注释曾经那样逐渐过时。
    """
    val_starts = [_split_value(s, "val_start", "test_start") for s in splits]
    if any(later <= earlier for earlier, later in zip(val_starts, val_starts[1:], strict=False)):
        raise RuntimeError(
            f"{source} produced folds that are not ordered oldest first: "
            f"val_starts {[str(v) for v in val_starts]}. Fold 0 is read as the "
            "earliest fold everywhere, and stage-04 artifacts carry these ids, so a "
            "descending set joins each fold against the wrong end of the sample. "
            "Renumber the source rather than reversing it at the call site."
        )
    # 要修改 ID，而不只是顺序。仅反转降序列表，会让第 0 折仍对应最新窗口，
    # 虽然列表看起来已按从旧到新排列；而所有连接操作都是按 ID 进行的。
    ids = [s["fold"] for s in splits]
    if ids != list(range(len(splits))):
        raise RuntimeError(
            f"{source} produced fold ids {ids} against list positions "
            f"{list(range(len(splits)))}. The list runs oldest first, so fold 0 is "
            "the earliest fold and the ids have to follow the positions - a "
            "downstream artifact is joined on the id, never on the position."
        )


def _split_value(split: dict[str, Any], *names: str) -> Any:
    """读取划分中存在的第一个键，使存储配置采用的键名仍能解析。"""
    for name in names:
        if split.get(name) is not None:
            return split[name]
    raise KeyError(f"split carries none of {names}: {sorted(split)}")


def most_recent_split(splits: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """验证窗口最晚结束的那一折。

    读取的是边界而非列表位置，因此无论该折位于列表哪一端都正确。
    调用方想要“最新一折”时应使用本函数；
    名为 ``last_fold`` 的 ``splits[-1]`` 取得的是*最早*一折。
    """
    if not splits:
        raise ValueError("No splits to choose from")
    return max(splits, key=lambda s: pd.Timestamp(s["val_end"]))


def earliest_train_start(splits: Sequence[dict[str, Any]]) -> pd.Timestamp:
    """所有折中最早的训练起点，即“全部可用历史”。

    留出集重新训练使用留出边界之前的全部历史，
    对应各折的 ``min(train_start)``，而非某一折自己的起点。
    读取单个折的 ``train_start`` 会使重训窗口短于应有范围，
    无论该折位于列表哪一端。
    """
    if not splits:
        raise ValueError("No splits to choose from")
    return min(pd.Timestamp(s["train_start"]) for s in splits)


def select_folds(
    splits: Sequence[dict[str, Any]],
    fold_ids: Iterable[int],
) -> list[dict[str, Any]]:
    """返回具有 *fold_ids* 的各折，保持它们在 *splits* 中出现的顺序。

    缩减必须说明保留**哪些**折，仅从有序列表一端取若干项无法表达这一点：
    在 ml4t-diagnostic 0.1.4 之前，``splits[:2]`` 保留最新两折；
    之后则保留最早两折，而且两种含义都未被明确记录，因此相同代码无提示地变成了另一项实验。
    有三个案例曾以这种方式缩减各折集合（#1076）。

    指定 ID 也使缩减范围能与窗口核对：读者可以将 ``[0, 1]`` 与各折表格对照，
    却无法在不知道列表由哪个版本生成的情况下，将 ``[:2]`` 与具体窗口对应。

    这与模型族对预览缩减中的 ``folds`` 键采用的约定相同：
    ``case_studies/utils/linear.py`` 和 ``case_studies/utils/gbm.py`` 均按 ID 筛选，
    并拒绝各折集合中不存在的 ID。``MAX_FOLDS = n`` 是其计数形式；
    测试执行工具在 ``tests/pm_helpers.py::PREVIEW_TRANSLATED_PARAMETERS`` 中，
    为每个接受 ``PREVIEW_REDUCTIONS`` 的 Notebook 将计数转换成 ID：
    ``list(range(n))``，即最早的 n 折。
    直接读取 ``MAX_FOLDS`` 的 Notebook 则向此处传入 ``range(MAX_FOLDS)``，含义相同。

    异常
    ------
    ValueError
        *fold_ids* 为空或包含各折集合中不存在的 ID 时抛出。
        若缩减无提示地保留少于请求数量的折，其报告名称就会与完整满足请求的运行相同。
    """
    requested = [int(fold_id) for fold_id in fold_ids]
    if not requested:
        raise ValueError("select_folds was given no fold ids; a reduction has to keep some fold")
    available = {int(_split_value(s, "fold")): s for s in splits}
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(
            f"fold reduction names {missing}, which the fold set does not carry - "
            f"it has {sorted(available)}. Reduce to ids that exist rather than to a "
            "count, so a set with fewer folds than expected fails here instead of "
            "reporting a smaller experiment under the same name."
        )
    wanted = set(requested)
    return [s for s in splits if int(_split_value(s, "fold")) in wanted]
