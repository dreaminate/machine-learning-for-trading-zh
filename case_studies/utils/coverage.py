"""根据已声明的验证集几何结构执行绝对覆盖率检查。

在本模块之前，流程已有三项覆盖率检查，但三者都只将结果与**同伴**比较：
``full_coverage_prediction_sql`` 保留 ``ic_n_days`` 等于相同 ``(split, family, label)`` 最大值的行；
周期计数将一次回测的观测数与另一次回测比较；``rank_returns_on_common_support`` 则取两个结果共有的
时期。相对检查无法发现所有同伴以同样方式出错的情况。若折过期、验证集边界不一致，或回测上游的
联接丢掉了整个窗口，每个候选结果都会损失同样的时段，彼此依然一致，因此三项检查都会通过。

本模块改为与**声明**比较：检查 ``setup.yaml`` 中声明的折边界，以及这些边界内标签产物实际包含的
交易时段。这是绝对参照，因此所有同伴一同出错时仍会被发现。

以下三个条件必须全部满足：

1. 实际包含的折与声明的折一致，且各折时间戳位于其声明窗口内；
2. 每个声明折内的每个交易时段至少包含一条预测；
3. 声明的各折覆盖整个声明窗口。

**检查若无法运行，绝不能伪装成已通过。** 若声明或标签产物不可用，此处所有入口都会抛出异常，而
不是返回空报告。2026-08-23 的实测表明，注册表查询在文件缺失时返回 ``[]``，会将“写到了其他地
方”和“什么都没写”混为同一观察结果，基于它的断言于是将问题错误归因到某一天。

覆盖率不等于交易活动。分配器一个月没有持仓，仍然可以具有完整覆盖率，只是没有建立仓位；收益为
零的平盘日仍是观测值，不是弃权。是否值得报告几乎不交易的策略，是另一个问题，也需要另行判断。
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import polars as pl
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.notebook_contracts import _first_present, _is_finite

__all__ = [
    "CoverageError",
    "absent_calendar_sessions",
    "assert_sessions_complete",
    "CoverageGap",
    "CoverageReport",
    "declared_sessions",
    "check_prediction_coverage",
    "check_backtest_input_coverage",
    "CrossSectionReport",
    "declared_cross_section",
    "check_prediction_cross_section",
    "feature_panel_keys",
    "BACKTEST_COVERAGE_MINIMUM",
]

_TIME_ALIASES = ("timestamp", "date", "datetime", "ts")
_SCORE_ALIASES = ("prediction", "y_score", "y_pred", "score", "signal", "weight")


class CoverageError(RuntimeError):
    """覆盖率不完整，或完全无法评估时抛出。"""


@dataclass(frozen=True)
class CoverageGap:
    """表示实际观测时段与声明时段的一种差异。"""

    kind: str
    fold: int | None
    detail: str
    n: int

    def __str__(self) -> str:
        where = "window" if self.fold is None else f"fold {self.fold}"
        return f"[{self.kind}] {where}: {self.detail}"


@dataclass(frozen=True)
class CoverageReport:
    case_study: str
    label: str
    split: str
    source: str
    declared_folds: int
    expected_sessions: int
    observed_sessions: int
    gaps: tuple[CoverageGap, ...]

    @property
    def complete(self) -> bool:
        return not self.gaps

    def summary(self) -> str:
        head = (
            f"{self.case_study}/{self.label}/{self.split} {self.source}: "
            f"{self.observed_sessions} of {self.expected_sessions} declared sessions "
            f"across {self.declared_folds} folds"
        )
        if self.complete:
            return f"{head} - complete"
        return "\n".join([f"{head} - INCOMPLETE"] + [f"  {gap}" for gap in self.gaps])

    def raise_if_incomplete(self) -> None:
        if not self.complete:
            raise CoverageError(self.summary())


def absent_calendar_sessions(
    session_dates: Iterable[date],
    *,
    calendar: str,
    known_absent: Iterable[date] = (),
) -> list[date]:
    """返回交易所实际开市、位于 *session_dates* 最早与最晚日期之间，但不在 *session_dates* 或 *known_absent*
    声明中的交易时段。

    通常会反向检查面板：逐个确认面板包含的日期交易所是否开市，并删除不符合的日期，以清除异常报价。
    这种方向无法发现这里的问题。交易所开市但数据档案没有记录的时段不会留下任何行可检查，因此
    不会触发异常，所有查询都会成功，只是缺失了一天的数据。`us_equities_panel` 唯一缺失时段的发现
    方式，是两个无关指标的计数相差一；这类缺陷通常只能这样自行暴露。

    这一点很重要，因为所有下游滚动窗口都按顺序读取输入，并将连续元素视为连续交易时段。方差递推、
    分数差分卷积和滚动平均都会把缺失时段两侧的间隔当成一天的价格变动。

    *known_absent* 是一项声明，而不是屏蔽规则：调用方声明其已确认的上游缺失时段，其他所有缺失都
    会返回给调用方并由其拒绝。

    日期若在该日结算，就算作一个交易时段；:meth:`TradingCalendar.get_sessions` 使用此规则，异常报价
    过滤器也使用同一规则，因此两种检查对交易时段的定义一致。遍历区间内的每个日历日期，可以列举
    交易所实际开市的时段，而不只是对档案中碰巧存在的日期分类。

    Args:
        session_dates: 面板的交易时段索引；顺序和重复项不影响结果。
        calendar: 交易所日历名称，取自 ``config/setup.yaml`` 中的 ``evaluation.calendar``。
        known_absent: 已确认在上游缺失的交易时段。

    Returns:
        返回未声明的缺失时段，按时间从早到晚排列。面板完整时返回空值。
    """
    present = {d.date() if isinstance(d, datetime) else d for d in session_dates}
    if not present:
        return []

    span = pd.date_range(str(min(present)), str(max(present)), freq="D", tz="UTC")
    settling = TradingCalendar(calendar).get_sessions(pd.DatetimeIndex(span))
    held = set(pd.DatetimeIndex(settling.to_numpy()).date) & set(span.date)
    declared = {d.date() if isinstance(d, datetime) else d for d in known_absent}
    return sorted(held - present - declared)


def assert_sessions_complete(
    session_dates: Iterable[date],
    *,
    calendar: str,
    known_absent: Iterable[date] = (),
    source: str,
) -> list[date]:
    """若交易所曾开市但无人声明该缺失时段，则拒绝接受此交易时段索引。

    这是 :func:`absent_calendar_sessions` 的拒绝执行版本，因此解释缺口为何重要的错误信息只写一处，
    无需复制到每个构建索引的笔记本中。

    返回落在此索引自身时间跨度内、且已声明的缺失时段，供调用方打印其有意容忍的内容。若调用方
    不容忍任何缺失，则返回空列表。

    :raises CoverageError: 当存在未被 *known_absent* 声明的缺失时段时抛出。
    """
    undeclared = absent_calendar_sessions(
        session_dates, calendar=calendar, known_absent=known_absent
    )
    if undeclared:
        shown = ", ".join(str(d) for d in undeclared[:10])
        more = "" if len(undeclared) <= 10 else f" (and {len(undeclared) - 10} more)"
        raise CoverageError(
            f"{source}: {len(undeclared)} {calendar} session(s) the exchange held that this "
            f"panel does not carry and nothing declared: {shown}{more}. A rolling window reads "
            "its input in order and treats consecutive elements as consecutive sessions, so a "
            "missing session is priced as though the gap across it were one period's move. "
            "Establish whether the session is absent upstream or dropped in a join, then either "
            "fix the join or declare the session."
        )
    present = {d.date() if isinstance(d, datetime) else d for d in session_dates}
    if not present:
        return []
    first, last = min(present), max(present)
    return sorted(
        d
        for d in (x.date() if isinstance(x, datetime) else x for x in known_absent)
        if first <= d <= last
    )


def _as_date(value) -> date:
    return value if isinstance(value, date) else value.date()


def _normalize_time(series: pl.Series) -> pl.Series:
    """将时间列统一为两侧比较时采用的表示形式。

    在本仓库中，声明与数据帧的时间类型确实不同：
    ``crypto_perps_funding/labels/fwd_ret_8h.parquet`` 保存的是 ``Datetime('ms', 'UTC')``，预测诊断
    数据则使用 ``Datetime('ms', None)``；而在回测读取数据帧之前，
    ``backtest_loaders.normalize_prediction_columns`` 会去除时区，并将 ``Date`` 转为
    ``Datetime``。带时区的值永远不等于不带时区的值，直接比较原始对象会把正确的预测集合报告为
    100% 缺失。此处与 ``backtest_loaders.py`` 保持一致，不另设约定，使门禁与实际流程行为相同。
    """
    dtype = series.dtype
    if dtype == pl.Date:
        return series.cast(pl.Datetime("us"))
    if dtype in (pl.String, pl.Utf8):
        return series.str.to_datetime().cast(pl.Datetime("us"))
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone:
            series = series.dt.replace_time_zone(None)
        return series.cast(pl.Datetime("us"))
    return series


def _time_column(columns: list[str]) -> str:
    column = _first_present(columns, _TIME_ALIASES)
    if column is None:
        raise CoverageError(
            f"no time column among {_TIME_ALIASES} in columns {sorted(columns)}; "
            "coverage cannot be evaluated"
        )
    return column


_FOLD_ALIASES = ("fold_id", "fold")


def _resolve_fold_column(columns: list[str], fold_column) -> str | None:
    """查找流程使用的两种折列名之一。

    线性和 GBM 路径写入 ``fold``（``prediction_folds/fold_*.parquet``；
    ``deep_learning.py`` 发布产物时会将 ``fold_id`` 重命名为 ``fold``），而
    ``backtest_loaders`` 仅在传入回测之前才将其改回 ``fold_id``。因此，若只查找 ``fold_id``，一半
    产物会静默跳过条件 (1)。这正发生在本文档引导调用方使用的生产端，属于本模块要防止的故障：
    检查无法运行，却被当作检查通过。
    """
    if fold_column is None:
        return None
    names = (fold_column,) if isinstance(fold_column, str) else tuple(fold_column)
    for name in names:
        if name in columns:
            return name
    return None


def _label_artifact(case_study: str, label: str, case_dir: Path | None) -> Path:
    if case_dir is None:
        from utils.paths import get_case_study_dir

        case_dir = get_case_study_dir(case_study)
    path = Path(case_dir) / "labels" / f"{label}.parquet"
    if not path.exists():
        raise CoverageError(
            f"label artifact {path} does not exist; the session axis is undefined and "
            "coverage cannot be evaluated"
        )
    return path


def _declared_windows(
    case_study: str, label: str, split: str
) -> list[tuple[int | None, date, date]]:
    """返回 ``split`` 声明的逐折时间窗口，并按最早优先排列。"""
    from case_studies.utils.cv_window import canonical_window, fold_boundaries

    if split == "holdout":
        window = canonical_window(case_study, label, split="holdout")
        if window is None:
            raise CoverageError(
                f"{case_study}/{label}: no holdout window configured; coverage cannot be evaluated"
            )
        return [(None, _as_date(window[0]), _as_date(window[1]))]

    folds = fold_boundaries(case_study, label)
    if not folds:
        raise CoverageError(
            f"{case_study}/{label}: no CV fold boundaries derivable from setup.yaml; "
            "coverage cannot be evaluated"
        )
    windows = [(int(f["fold"]), _as_date(f["val_start"]), _as_date(f["val_end"])) for f in folds]
    return sorted(windows, key=lambda w: w[1])


def _session_axis(case_study: str, label: str, case_dir: Path | None) -> pl.Series:
    """返回案例研究能够生成预测的所有时间戳，并按最早优先排列。"""
    path = _label_artifact(case_study, label, case_dir)
    columns = pl.scan_parquet(path).collect_schema().names()
    time_col = _time_column(columns)
    if label not in columns:
        raise CoverageError(f"{path} has no column named {label!r}; coverage cannot be evaluated")

    axis = (
        pl.scan_parquet(path)
        .filter(pl.col(label).is_not_null())
        .select(pl.col(time_col))
        .unique()
        .sort(time_col)
        .collect()
        .get_column(time_col)
    )
    if axis.is_empty():
        raise CoverageError(
            f"{path} carries no non-null {label!r}; the session axis is empty and "
            "coverage cannot be evaluated"
        )
    return _normalize_time(axis)


def _sealed(case_study: str, label: str, axis: pl.Series) -> pl.Series:
    """删除验证集末尾因结果跨度封印而不纳入的时段。

    声明的 ``val_end`` 是日历日期，而封印长度按标签自身的跨度设置，该跨度可能短于一天。对于 8 小时
    频率的案例研究，最后一折会在某日中途结束；若按日期粒度定义窗口，就会多声明最多一个频率步长。
    此处不重复推导规则，而是调用折生成器使用的同一 ``_purge_holdout_touching_validation``，使预期
    窗口通过共享实现与折边界保持一致，而不是依靠两份实现碰巧一致。
    """
    import numpy as np
    import pandas as pd

    from case_studies.utils.cv_window import _holdout_window, _load_setup_yaml
    from utils.artifact_specs import resolve_label_horizon, resolve_market_semantics
    from utils.cv_splits import (
        _map_calendar_id,
        _purge_holdout_touching_validation,
        normalize_label_buffer,
    )

    holdout = _holdout_window(case_study)
    if holdout is None:
        return axis
    setup = _load_setup_yaml(case_study)
    horizon = resolve_label_horizon(case_study, label, setup)
    if not horizon:
        return axis
    # generate_cv_splits 会先映射日历 ID 并规范化 buffer，再调用 purge 函数；若此处传入原始值，对于
    # 24/7 全天交易、且跨度形如 NdD 的案例研究就会走到不同分支，导致预期窗口与本应按构造保持一致的
    # 折边界不一致。
    calendar = _map_calendar_id(resolve_market_semantics(case_study, setup).get("calendar"))

    stamps = pd.DatetimeIndex(axis.to_list())
    kept = _purge_holdout_touching_validation(
        np.arange(len(stamps)),
        stamps,
        holdout_start=str(holdout[0]),
        outcome_horizon=normalize_label_buffer(str(horizon)),
        calendar_id=calendar,
    )
    return axis.gather(kept.tolist())


def declared_sessions(
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    decision_axis: pl.Series | None = None,
) -> dict[int | None, list]:
    """返回每个声明折包含的交易时段，并按 fold ID 索引（留出集使用 ``None``）。

    交易时段是在案例研究自身频率下，标签产物中确实存在且标签非空的时间戳。直接从案例研究实际交
    易的数据读取时间轴，而不是合成日历，因此日频股票、8 小时频率永续合约和分钟级微观结构数据
    都可使用同一实现。

    ``decision_axis`` 会进一步缩小到模型实际可能作出决策的时点；若调用方的特征面板比标签文件更
    窄，就必须传入该轴。输入数据源发生中断时，两者会不同：远期收益只根据价格计算，因此仍然存
    在；依赖中断数据源构造的特征则缺失。于是标签产物可能声明模型实际上从未有机会预测的时段。
    ``crypto_perps_funding`` 有两处此类情况：premium-index 数据源从 2021-08-27 起中断 57 天；缩减
    后用于 CI 的面板从 2022-11-02 起又缺失 31 天，而完整资产池可从另一份合约补齐。若不缩小时间
    轴，门禁就会因模型没有预测其无法观察的时段而错误报告不完整。

    该轴只会缩小，不会扩大：若时间戳不在标签产物中，即使面板包含它，也不会因此成为声明时段。

    对于 ``split='validation'``，会先按留出集边界封印时间轴，因此最后一折不需要预测结果会落入留
    出集的时段。
    """
    windows = _declared_windows(case_study, label, split)
    axis = _session_axis(case_study, label, case_dir)
    if split != "holdout":
        axis = _sealed(case_study, label, axis)
    if decision_axis is not None:
        observable = _normalize_time(decision_axis.unique())
        axis = axis.filter(axis.is_in(observable.implode()))
        if axis.is_empty():
            raise CoverageError(
                f"{case_study}/{label}: the decision axis and the label artifact share no "
                "timestamp, so no session could be declared"
            )

    axis_dates = axis.dt.date() if axis.dtype != pl.Date else axis
    frame = pl.DataFrame({"session": axis, "on": axis_dates})

    sessions: dict[int | None, list] = {}
    for fold, start, end in windows:
        inside = frame.filter(pl.col("on").is_between(start, end))
        sessions[fold] = inside.get_column("session").to_list()
    return sessions


def _reject_label_mismatch(
    frame: pl.DataFrame, *, case_study: str, label: str, split: str, source: str
) -> None:
    """拒绝将数据帧与其并非基于之生成的标签进行比较。

    声明的时间轴按标签自身的结果跨度确定；若传入变体预测，却使用案例研究的主标签，会产生幅度小、
    看似合理但完全虚假的缺口。``crypto_perps_funding`` 的实测示例：8 小时标签声明 2,189 个验证
    时段，24 小时标签声明 2,187 个，因为在 24 小时跨度下，2023-12-31 00:00 的决策结果会落入留出
    集，必须清除。若用 8 小时标签检查 24 小时产物，就会恰好报告缺失两个时段，但实际并无缺失。

    仅靠时间戳只能在一个方向上识别这种不匹配：较短的声明跨度会使实际数据帧成为声明范围的严格
    子集，任何条件都无法区分这是标签不匹配还是真正缺失。因此，若数据帧有自己的 ``label`` 列，
    就从该列检查；若没有该列，则跳过检查，而不是在缺少证据时作断言。
    """
    if "label" not in frame.columns:
        return
    present = frame.get_column("label").unique().drop_nulls().to_list()
    if not present or present == [label]:
        return
    raise CoverageError(
        f"{case_study}/{label}/{split} {source}: the frame carries label(s) "
        f"{sorted(str(v) for v in present)}, not {label!r}. The declared session axis "
        "is sized by the label's outcome horizon, so checking one label's predictions "
        "against another's declaration reports a gap that is not there. Pass the label "
        "the frame was produced under."
    )


def _coverage(
    frame: pl.DataFrame,
    *,
    case_study: str,
    label: str,
    split: str,
    source: str,
    case_dir: Path | None,
    fold_column: tuple[str, ...] | str | None,
    decision_axis: pl.Series | None = None,
    folds: Sequence[int] | None = None,
) -> CoverageReport:
    if frame.is_empty():
        raise CoverageError(
            f"{case_study}/{label}/{split} {source}: frame is empty; a check that cannot "
            "run must not read as a pass"
        )

    _reject_label_mismatch(frame, case_study=case_study, label=label, split=split, source=source)

    time_col = _time_column(frame.columns)
    windows = _declared_windows(case_study, label, split)
    expected = declared_sessions(
        case_study, label, split=split, case_dir=case_dir, decision_axis=decision_axis
    )
    if folds is not None:
        # 缩减运行只拟合它声明的折；若仍按所有折衡量，缩减本身就会被报告为缺口。在此处缩小范围，而
        # 不是交给调用方处理，可确保下方所有条件仍与声明比较：窗口仍来自 setup.yaml，数据帧中存在但
        # 不在子集内的折仍会作为未声明折被拒绝。
        keep = {int(fold) for fold in folds}
        if not keep:
            raise CoverageError(
                f"{case_study}/{label}/{split}: an empty fold subset asks for no coverage at all"
            )
        declared_ids = {fold for fold, _, _ in windows if fold is not None}
        unknown = sorted(keep - declared_ids)
        if unknown:
            raise CoverageError(
                f"{case_study}/{label}/{split}: folds {unknown} are not declared in setup.yaml, "
                f"which declares {sorted(declared_ids)}; a subset can only narrow"
            )
        windows = [window for window in windows if window[0] in keep]
        expected = {fold: sessions for fold, sessions in expected.items() if fold in keep}

    observed = _normalize_time(frame.select(pl.col(time_col)).unique().get_column(time_col))
    observed_set = set(observed.to_list())

    resolved_fold = _resolve_fold_column(frame.columns, fold_column)
    if fold_column is not None and resolved_fold is None and split != "holdout":
        raise CoverageError(
            f"{case_study}/{label}/{split} {source}: no fold column among "
            f"{_FOLD_ALIASES} in columns {sorted(frame.columns)}. The fold checks cannot "
            "run, and a check that cannot run must not read as a pass; pass "
            "fold_column=None to ask for session coverage only."
        )

    gaps: list[CoverageGap] = []

    # (1) 实际包含的折必须是已声明的折。
    if resolved_fold and split != "holdout":
        declared_ids = {fold for fold, _, _ in windows if fold is not None}
        present_ids = set(frame.get_column(resolved_fold).unique().to_list())
        for missing in sorted(declared_ids - present_ids):
            gaps.append(
                CoverageGap(
                    "missing_fold",
                    missing,
                    "declared in setup.yaml, absent from the frame",
                    0,
                )
            )
        for extra in sorted(present_ids - declared_ids):
            gaps.append(
                CoverageGap(
                    "undeclared_fold",
                    extra,
                    "present in the frame, not declared in setup.yaml - a stale fold",
                    0,
                )
            )
        bounds = {fold: (start, end) for fold, start, end in windows if fold is not None}
        for fold in sorted(declared_ids & present_ids):
            start, end = bounds[fold]
            stamps = _normalize_time(
                frame.filter(pl.col(resolved_fold) == fold).get_column(time_col).unique()
            )
            if stamps.is_empty():
                continue
            as_dates = stamps.dt.date() if stamps.dtype != pl.Date else stamps
            outside = int((~as_dates.is_between(start, end)).sum())
            if outside:
                gaps.append(
                    CoverageGap(
                        "out_of_window",
                        fold,
                        f"{outside} timestamps outside the declared [{start}, {end}]",
                        outside,
                    )
                )

    # (2) 每个声明折内的每个交易时段至少有一行。预测路径已由 `check_prediction_coverage` 删除无分数行，
    #     因此其中的行就是预测；回测输入帧不要求包含分数。
    expected_total = 0
    for fold, sessions in expected.items():
        expected_total += len(sessions)
        missing = [s for s in sessions if s not in observed_set]
        if missing:
            gaps.append(
                CoverageGap(
                    "missing_sessions",
                    fold,
                    f"{len(missing)} of {len(sessions)} declared sessions absent, "
                    f"first {missing[0]}, last {missing[-1]}",
                    len(missing),
                )
            )

    # (3) 已声明的折必须覆盖整个声明窗口。
    if split != "holdout" and len(windows) > 1:
        for (_, _, end), (next_fold, next_start, _) in zip(windows, windows[1:]):
            if next_start <= end:
                continue
            unaccounted = [
                s
                for s in _sessions_between(
                    case_study, label, end, next_start, case_dir, decision_axis
                )
            ]
            if unaccounted:
                gaps.append(
                    CoverageGap(
                        "unaccounted_window",
                        next_fold,
                        f"{len(unaccounted)} sessions between {end} and {next_start} "
                        "belong to no declared fold",
                        len(unaccounted),
                    )
                )

    # (4) 不得包含任何位于所有声明窗口之外的观测。条件 (1) 可逐折检查此项，但前提是存在折列，且仅用于
    # 验证集；若缺少此项，包含验证集时段或留出集之后时段的留出帧仍会报告完整，而
    # observed_sessions 会计入声明从未要求的行，导致摘要显示“N of N”，尽管数据帧实际包含额外内容。
    declared_all = {session for sessions in expected.values() for session in sessions}
    extras = sorted(observed_set - declared_all)
    if extras:
        gaps.append(
            CoverageGap(
                "out_of_window",
                None,
                f"{len(extras)} timestamps belong to no declared {split} window, "
                f"first {extras[0]}, last {extras[-1]}",
                len(extras),
            )
        )

    return CoverageReport(
        case_study=case_study,
        label=label,
        split=split,
        source=source,
        declared_folds=len(windows),
        expected_sessions=expected_total,
        observed_sessions=len(observed_set),
        gaps=tuple(gaps),
    )


def _sessions_between(
    case_study: str,
    label: str,
    after: date,
    before: date,
    case_dir: Path | None,
    decision_axis: pl.Series | None = None,
) -> list:
    """从标签产物自身的时间轴中，返回两个日期之间（不含端点）的交易时段。

    ``decision_axis`` 会以相同方式、基于相同原因缩小此范围：两折之间若数据源中断，标签产物可能仍
    含有模型无法作出决策的时段。若将其报告为未覆盖，就相当于门禁把数据源问题误判成折划分问题。
    """
    axis = _sealed(case_study, label, _session_axis(case_study, label, case_dir))
    if decision_axis is not None:
        observable = _normalize_time(decision_axis.unique())
        axis = axis.filter(axis.is_in(observable.implode()))
    as_dates = axis.dt.date() if axis.dtype != pl.Date else axis
    keep = (as_dates > after) & (as_dates < before)
    return axis.filter(keep).to_list()


def _scored_rows(frame: pl.DataFrame, *, case_study: str, label: str, split: str) -> pl.DataFrame:
    """只保留实际包含分数的预测行。

    ``_coverage`` 只要某时段存在一行，就会将其计为已观测。但预测路径要求的不只是有行：若数据帧
    完全没有分数列，或分数全部为空，按行统计就会把从未产生预测的完整决策集合误报为已覆盖。

    空值还不是全部问题。NaN 和无穷值都不为空，但无法参与排序，因此只包含这些值的时段与只包含
    空值的时段一样，没有有效决策。这里采用与 IC 序列相同的 ``_is_finite`` 判定；对于非浮点列，
    条件就只是值非空。
    """
    score_col = _first_present(frame.columns, _SCORE_ALIASES)
    if score_col is None:
        raise CoverageError(
            f"{case_study}/{label}/{split} predictions: no prediction column among "
            f"{_SCORE_ALIASES} in columns {sorted(frame.columns)}. A frame with no score "
            "is not a prediction set, and a check that cannot run must not read as a pass."
        )
    scored = frame.filter(_is_finite(frame.schema[score_col], score_col))
    if scored.is_empty():
        raise CoverageError(
            f"{case_study}/{label}/{split} predictions: no finite value in {score_col!r} across "
            f"{frame.height} rows; the frame carries sessions but no predictions."
        )
    return scored


def check_prediction_coverage(
    predictions: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    fold_column: tuple[str, ...] | str | None = _FOLD_ALIASES,
    raise_on_gap: bool = True,
    decision_axis: pl.Series | None = None,
    folds: Sequence[int] | None = None,
) -> CoverageReport:
    """断言预测集合覆盖声明的验证集几何结构。

    应在生成预测的阶段调用，早于任何下游读取。对于希望先展示报告再失败的笔记本，设置
    ``raise_on_gap=False`` 会返回报告。

    条件 (2) 按本模块文档中的定义检查：每个交易时段至少有一条**预测**，而不只是存在一行。必须提供
    分数列，且测量几何结构之前会删除分数为空的行。因此，若数据帧为每个声明时段都包含时间戳，却
    没有任何可用分数，就会报告缺口而不是 ``complete``。该要求放在此处，而不是共享的 ``_coverage``，
    因为 ``check_backtest_input_coverage`` 也使用该辅助函数，回测输入帧不一定带有分数列。
    """
    scored = _scored_rows(predictions, case_study=case_study, label=label, split=split)
    report = _coverage(
        scored,
        case_study=case_study,
        label=label,
        split=split,
        source="predictions",
        case_dir=case_dir,
        fold_column=fold_column,
        decision_axis=decision_axis,
        folds=folds,
    )
    if raise_on_gap:
        report.raise_if_incomplete()
    return report


def check_backtest_input_coverage(
    signals: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    fold_column: tuple[str, ...] | str | None = _FOLD_ALIASES,
    raise_on_gap: bool = True,
    decision_axis: pl.Series | None = None,
) -> CoverageReport:
    """断言回测即将使用的数据帧仍覆盖声明范围。

    此检查与 ``check_prediction_coverage`` 分开，因为完整的预测集合可能在输入回测前被缩减为部分
    集合。``crypto_perps_funding`` 的实测示例：与共形宽度做内联接时，整折数据曾被静默丢弃；原因
    是 ``backtest_runner`` 会删除不支持的*时间戳*，但遇到不支持的*标的*会报错
    （``backtest_runner.py:2239``）。检查回测输出不会发现这一问题——回测仍报告完整收益集合，因为
    平盘日的收益零也是一条观测。
    """
    report = _coverage(
        signals,
        case_study=case_study,
        label=label,
        split=split,
        source="backtest input",
        case_dir=case_dir,
        fold_column=fold_column,
        decision_axis=decision_axis,
    )
    if raise_on_gap:
        report.raise_if_incomplete()
    return report


# ---------------------------------------------------------------------------
# 上述交易时段检查无法发现的横截面缺失
# ---------------------------------------------------------------------------
#
# 本模块开头的条件 (1)-(3) 都只检查时间轴：包含哪些折、各折包含哪些时段，以及这些折是否覆盖整个窗口。
# 某家族即使只为一半标的预测，却覆盖了每个时段，仍会满足这三个条件。这不是假设情况：
# `case_studies/utils/sequence_dataset.py:215` 会在标的少于 `lookback + 1` 根 bar 时，将该标的整折丢弃；
# `:233` 会丢弃所有前置窗口跨越时期缺口的端点。2026-09-07 的测量显示，`deep_learning` 在
# `sp500_equity_option_analytics` 的 529 个标的中有 258 个从未获得预测，在 `sp500_options` 的 522 个
# 标的中有 288 个从未获得预测；但其交易时段覆盖率完整，所有同伴检查也都认为它正常。
#
# 这不只是结果错误，也会让问题无法察觉：训练身份中的 `expected_prediction_keys` 记录模型*声明*会提供的
# 预测，完整性机制再按该声明检查交付。某个家族若缩小资产池，也会同时缩小自己的声明，因此按自身
# 口径是完整的，随后还会与未缩小资产池的家族一起排名。
#
# 此处改为直接按标签声明的范围比较：声明时段内每个标签非空的实体都必须有一条预测。

_ENTITY_ALIASES = ("symbol", "product", "asset", "ticker", "pair", "instrument")


def _entity_column(columns: list[str], *, where: str) -> str:
    column = _first_present(columns, _ENTITY_ALIASES)
    if column is None:
        raise CoverageError(
            f"no entity column among {_ENTITY_ALIASES} in {where} columns {sorted(columns)}; "
            "the cross-section cannot be evaluated"
        )
    return column


@dataclass(frozen=True)
class CrossSectionReport:
    """衡量结果实际覆盖了多少已声明的 ``(entity, session)`` 网格。

    使用两个分母，因为家族没有交付任何内容，与输入中本来就没有任何内容，会产生相同的短缺率，但
    二者是不同缺陷。``expected`` 是标签声明的范围；``achievable`` 是调用方输入面板实际提供的部分，
    未提供面板时为 ``None``。

    在 ``sp500_equity_option_analytics`` 上测得：248,460 个声明键中，有 53,712 个在
    ``features/financial.parquet`` 中有标签但没有对应行（21.6%）。每个家族都恰好缺少这些键，因此
    若门禁只以标签范围为分母，就会因为一个并非家族造成的短缺而拒绝全部五个家族；相比之下，
    ``deep_learning`` 额外缺失 68,564 个、``latent_factors`` 额外缺失 16,979 个——这些才是真正
    应关注的问题，却会被赋予与共同底数同等的权重。
    """

    case_study: str
    label: str
    split: str
    source: str
    expected: int
    delivered: int
    achievable: int | None
    delivered_achievable: int | None
    never_scored: tuple[str, ...]
    partially_scored: tuple[str, ...]
    entities_declared: int
    per_fold: tuple[tuple[int | None, int, int], ...]

    @property
    def coverage(self) -> float:
        """标签声明范围的覆盖率：实际报告所用的分母。"""
        return self.delivered / self.expected if self.expected else 0.0

    @property
    def achievable_coverage(self) -> float | None:
        """输入面板实际提供范围的覆盖率；若未提供面板，则返回 ``None``。"""
        if self.achievable is None:
            return None
        return self.delivered_achievable / self.achievable if self.achievable else 0.0

    @property
    def accountable_coverage(self) -> float:
        """门禁应拒绝的依据：模型自身造成的短缺，而非输入数据的短缺。

        未提供面板时回退到 :attr:`coverage`，因此无法指定可达范围的调用方仍需按标签声明范围评估，
        而不是没有分母。
        """
        narrowed = self.achievable_coverage
        return self.coverage if narrowed is None else narrowed

    @property
    def missing(self) -> int:
        return self.expected - self.delivered

    @property
    def complete(self) -> bool:
        return self.missing == 0

    def summary(self) -> str:
        head = (
            f"{self.case_study}/{self.label}/{self.split} {self.source}: "
            f"{self.delivered} of {self.expected} declared (entity, session) pairs "
            f"({self.coverage:.1%}) across {self.entities_declared} entities"
        )
        if self.achievable is not None:
            head += (
                f"; of the {self.achievable} its input panel offered it carries "
                f"{self.delivered_achievable} ({self.accountable_coverage:.1%})"
            )
        if self.complete:
            return f"{head} - complete"
        lines = [f"{head} - {self.missing} missing"]
        if self.never_scored:
            shown = ", ".join(self.never_scored[:10])
            more = f" (+{len(self.never_scored) - 10} more)" if len(self.never_scored) > 10 else ""
            lines.append(f"  never scored ({len(self.never_scored)}): {shown}{more}")
        if self.partially_scored:
            lines.append(f"  scored in part ({len(self.partially_scored)} entities)")
        for fold, delivered, expected in self.per_fold:
            if delivered < expected:
                where = "window" if fold is None else f"fold {fold}"
                lines.append(f"  {where}: {delivered} of {expected}")
        return "\n".join(lines)

    def raise_if_below(self, minimum: float) -> None:
        if self.accountable_coverage < minimum:
            raise CoverageError(
                f"coverage {self.accountable_coverage:.1%} is below {minimum:.1%}\n{self.summary()}"
            )


# 每个进程会针对所检查的每组预测重复请求同一个横截面；答案只取决于案例研究、标签、拆分和注册表
# 目录，不取决于被检查的具体成员。`undercovered_prediction_members` 会强制遍历所有成员，因此
# nasdaq100_microstructure 曾对同一个 9.6M 行数据帧重建 784 次：每次耗时 5.9 秒，而读取 parquet 仅
# 需 0.14 秒，联接需 1.3 秒；一次扫描启动前，该函数就耗去了 8,608 秒中的 4,600 秒。缓存键使用解析
# 后的目录，而不是传入参数，这样 `None` 和显式路径可以命中同一条缓存。
#
# 仅缓存 `decision_axis is None` 的调用：Series 不可哈希，调用方缩小时间轴后每次询问的范围也不同。
# 缓存项是数据帧本身；这是安全的，因为消费者执行 filter、join 或 select 时都会返回新数据帧。标签
# 产物由更早的阶段写入，运行期间不会变化，因此进程内无需失效处理；`declared_cross_section.cache_clear()`
# 供会写入标签产物的测试使用。
_CROSS_SECTION_CACHE: dict[tuple[str, str, str, str], pl.DataFrame] = {}


# 缓存输入面板中互不重复的 `(entity, session)` 键；下方的 `check_prediction_cross_section` 使用
# `id(input_panel)` 作为键，并保留该数据帧的引用，避免缓存项存续期间 id 被其他对象复用。将其在此
# 声明，便于一次调用清除两种备忘缓存。
#
# 特意不按案例研究、标签、拆分或折设置缓存键：缓存内容仅由面板决定。若缓存依赖声明的横截面，就
# 必须列出所有会缩小横截面的输入；该列表无法保证不遗漏，见使用位置的注释。
_PANEL_KEYS_CACHE: dict[int, tuple[pl.DataFrame, pl.DataFrame]] = {}


def _clear_cross_section_cache() -> None:
    """清除两个备忘缓存，用于在同一进程内重写标签产物的测试。"""
    _CROSS_SECTION_CACHE.clear()
    _PANEL_KEYS_CACHE.clear()


def declared_cross_section(
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    case_dir: Path | None = None,
    decision_axis: pl.Series | None = None,
) -> pl.DataFrame:
    """返回案例研究承诺为其生成预测的所有 ``(fold, entity, session)``。

    交易时段来自 ``declared_sessions``，因此此处直接沿用其中的封印、折边界和 ``decision_axis`` 缩小
    规则，不另行推导。实体来自这些时段的标签产物：标签非空的实体表示模型有机会为其排序。

    返回列为 ``fold``、``entity`` 和 ``session``。返回时会重命名实体列，因为两侧列名可能不同：
    ``cme_futures`` 的标签以 ``product`` 为键，而预测面板以 ``symbol`` 为键；若按源列名比较，就会
    把每一行都报告为缺失。
    """
    key = (case_study, label, split, str(_label_artifact(case_study, label, case_dir)))
    if decision_axis is None and key in _CROSS_SECTION_CACHE:
        return _CROSS_SECTION_CACHE[key]

    sessions = declared_sessions(
        case_study, label, split=split, case_dir=case_dir, decision_axis=decision_axis
    )
    path = _label_artifact(case_study, label, case_dir)
    columns = pl.scan_parquet(path).collect_schema().names()
    time_col = _time_column(columns)
    entity_col = _entity_column(columns, where=f"label artifact {path.name}")
    if label not in columns:
        raise CoverageError(f"{path} has no column named {label!r}; the cross-section is undefined")

    panel = (
        pl.scan_parquet(path)
        .filter(pl.col(label).is_not_null())
        .select(
            pl.col(entity_col).cast(pl.String).alias("entity"),
            pl.col(time_col).alias("session"),
        )
        .unique()
        .collect()
    )
    panel = panel.with_columns(_normalize_time(panel.get_column("session")).alias("session"))

    parts = [
        panel.filter(pl.col("session").is_in(pl.Series(values).implode())).with_columns(
            pl.lit(fold, dtype=pl.Int64).alias("fold")
        )
        for fold, values in sessions.items()
        if values
    ]
    if not parts:
        raise CoverageError(
            f"{case_study}/{label}/{split}: no declared fold carries a session, so the "
            "cross-section is empty and coverage cannot be evaluated"
        )
    result = pl.concat(parts).select("fold", "entity", "session")
    if decision_axis is None:
        _CROSS_SECTION_CACHE[key] = result
    return result


def check_prediction_cross_section(
    predictions: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    split: str = "validation",
    source: str = "predictions",
    case_dir: Path | None = None,
    decision_axis: pl.Series | None = None,
    input_panel: pl.DataFrame | None = None,
    folds: Collection[int] | None = None,
    eligible_entities: Mapping[int, Collection[str]] | None = None,
    minimum: float | None = None,
) -> CrossSectionReport:
    """根据标签声明的 ``(entity, session)`` 网格衡量预测集合。

    ``input_panel`` 是该阶段拟合时使用的数据帧，例如特征面板或合并后的设计矩阵。若提供它，就会将
    短缺分解为阶段继承的部分和阶段自身造成的部分，并只对后者应用 ``minimum``。任何包含实体列和
    时间列的数据帧都可使用；这里只读取互不重复的键。

    覆盖率低于 ``minimum`` 时会抛出异常；默认则返回报告，由调用方决定如何处理，因为仅凭数值无
    法区分合理原因（例如预热窗口，或某家族确实无法交易的资产池）和实际缺陷。

    某实体在所有折中都缺失，与某实体只缺少最初几周，会得到相同百分比，但属于不同故障；因此
    ``never_scored`` 和 ``partially_scored`` 会分开报告。

    ``eligible_entities`` 会按折缩小 *symbol* 维度，只保留运行自身的面板构建器会纳入的实体。上文
    的折缩小刻意保留面板中的标的维度，因为家族在实际运行的折中丢失了标的仍应承担相应缺失——此
    规则不变。唯一未被覆盖的情况是：模型构建器在拟合前拒绝某个实体；这不算模型丢失了该标的，
    因为输入中从未提供它，若仍计入分母就是让模型承担无法达到的范围。目前只有
    ``latent_factors/pca`` 属于此情况（``latent_factors.panel.PERSISTENT_PANEL_MODELS``）；纳入集合
    来自构建器自身调用的同一个函数 ``eligible_persistent_entities``，因此二者不会漂移。在已纳入
    实体中，所有时段仍完整计入；若成员缺失其实际持有实体的某个时段，仍会判定失败。

    ``folds`` 是本次运行被要求生成的折维度，不能从案例研究本身推导：``declared_sessions`` 从配置中
    读取折窗口，会列出所有已配置的折，不论本次运行实际执行了哪些折。若运行只拟合了其中一部分，
    却仍按全部折计数，即使每个已拟合折都完整，覆盖率也会按两者总数之比降低。传入本次运行声明
    的折后，就只在这些折内衡量短缺；标的维度不变，因此家族在其实际运行的折中丢失的标的仍须计入。
    """
    scored = _scored_rows(predictions, case_study=case_study, label=label, split=split)
    entity_col = _entity_column(scored.columns, where=f"{source} frame")
    time_col = _time_column(scored.columns)
    got = scored.select(
        pl.col(entity_col).cast(pl.String).alias("entity"),
        pl.col(time_col).alias("session"),
    ).unique()
    got = got.with_columns(_normalize_time(got.get_column("session")).alias("session"))

    want = declared_cross_section(
        case_study, label, split=split, case_dir=case_dir, decision_axis=decision_axis
    )
    if folds is not None:
        kept = sorted(folds)
        want = want.filter(pl.col("fold").is_in(pl.Series(kept, dtype=pl.Int64).implode()))
        if want.is_empty():
            raise CoverageError(
                f"{case_study}/{label}/{split}: the run declares fold(s) {kept} and the "
                "configuration declares none of them, so the cross-section is empty and "
                "coverage cannot be evaluated"
            )
    if eligible_entities is not None:
        admitted = pl.DataFrame(
            [
                {"fold": int(fold), "entity": str(entity)}
                for fold, entities in eligible_entities.items()
                for entity in entities
            ],
            schema={"fold": pl.Int64, "entity": pl.String},
        )
        if admitted.is_empty():
            raise CoverageError(
                f"{case_study}/{label}/{split}: the run's panel builder admitted no entity "
                "in any declared fold, so the cross-section is empty and coverage cannot be "
                "evaluated"
            )
        want = want.join(admitted, on=["fold", "entity"], how="semi")
        if want.is_empty():
            raise CoverageError(
                f"{case_study}/{label}/{split}: no entity the run's panel builder admitted "
                "appears in the declared cross-section, so coverage cannot be evaluated"
            )
    delivered = want.join(got, on=["entity", "session"], how="semi")
    missing = want.join(got, on=["entity", "session"], how="anti")

    achievable = delivered_achievable = None
    if input_panel is not None:
        # `offered` 是面板中互不重复的 `(entity, session)` 键。调用方若遍历所有在役成员，就会为每个成员
        # 重新构建一次：nasdaq100_microstructure 的 16.9M 行面板去重需 1.26 秒，而读取该成员自己的预测
        # 只需 0.14 秒。因此缓存该集合，但不缓存缩小到它的 `reachable`（`want` 的子集）。
        #
        # **备忘缓存只保存不受范围缩小影响的内容。** `offered` 只由 `input_panel` 决定。旧版缓存的是由
        # `want` 派生的 `reachable`，缓存键却靠手工列举 `want` 的输入；若后来增加了未列入键中的范围缩
        # 小参数，就会读取按更大范围构建的缓存，并用调用刚缩小掉的分母计算成员覆盖率——代码正确，
        # 数值错误，且不报异常。`eligible_entities` 就曾触发此问题；手工列表也永远受限于开发者记得
        # `want` 依赖哪些输入。缓存键只取决于面板，之后新增的参数都不会使此条目过期。
        #
        # 联接改为按成员执行，采用相同方式测得需 1.07 秒。这是该特性的成本，只针对调用方可采取行动的
        # 成员，而不是全部已发布成员；见 `prediction_members_in_force` 的 `candidates`，这使成本可控。
        #
        # 缓存键保存 `id(input_panel)`，缓存项则持有数据帧引用，因此条目有效期间该 id 不会被其他面板
        # 重用：一个 id 在所有存活对象之间唯一，而该引用会使该对象保持存活。
        cached = _PANEL_KEYS_CACHE.get(id(input_panel))
        if cached is not None and cached[0] is input_panel:
            offered = cached[1]
        else:
            # `feature_panel_keys` 已返回规范的两列；调用方传入原始面板时则在此解析。若没有此分支，规范
            # 结构反而会失败，因为 "entity" 不属于面板允许使用的源列名称。
            if {"entity", "session"} <= set(input_panel.columns):
                panel_entity, panel_time = "entity", "session"
            else:
                panel_entity = _entity_column(input_panel.columns, where="input panel")
                panel_time = _time_column(input_panel.columns)
            offered = input_panel.select(
                pl.col(panel_entity).cast(pl.String).alias("entity"),
                pl.col(panel_time).alias("session"),
            ).unique()
            offered = offered.with_columns(
                _normalize_time(offered.get_column("session")).alias("session")
            )
            _PANEL_KEYS_CACHE[id(input_panel)] = (input_panel, offered)
        reachable = want.join(offered, on=["entity", "session"], how="semi")
        achievable = reachable.height
        delivered_achievable = reachable.join(got, on=["entity", "session"], how="semi").height

    scored_entities = set(delivered.get_column("entity").unique().to_list())
    missing_entities = set(missing.get_column("entity").unique().to_list())
    per_fold = tuple(
        (
            None if row["fold"] is None else int(row["fold"]),
            int(row["delivered"]),
            int(row["expected"]),
        )
        for row in want.group_by("fold")
        .agg(expected=pl.len())
        .join(delivered.group_by("fold").agg(delivered=pl.len()), on="fold", how="left")
        .with_columns(pl.col("delivered").fill_null(0))
        .sort("fold", nulls_last=True)
        .iter_rows(named=True)
    )

    report = CrossSectionReport(
        case_study=case_study,
        label=label,
        split=split,
        source=source,
        expected=want.height,
        delivered=delivered.height,
        achievable=achievable,
        delivered_achievable=delivered_achievable,
        never_scored=tuple(sorted(missing_entities - scored_entities)),
        partially_scored=tuple(sorted(missing_entities & scored_entities)),
        entities_declared=want.get_column("entity").n_unique(),
        per_fold=per_fold,
    )
    if minimum is not None:
        report.raise_if_below(minimum)
    return report


#: 预测集合进入回测前，必须覆盖可达横截面的最低比例。
#: 若模型覆盖了输入范围的 98%，通常是预热期或假日所致；若只覆盖三分之二，则可能丢失了整个资产池，
#: 将它与完整同伴排名就等于比较两项不同实验。2026-09-08 对七个案例研究的测量显示，linear、gbm 和
#: tabular_dl 在所有案例中均达到 100%，因此该阈值不会拒绝完整结果，也不是为放过已知有问题的家族
#: 而调出的阈值。
BACKTEST_COVERAGE_MINIMUM = 0.98


def feature_panel_keys(case_dir: Path | str) -> pl.DataFrame | None:
    """返回案例研究建模面板提供给模型的所有 ``(entity, session)`` 对。

    这是所有模型家族共同面对的覆盖上限：如果某个键有标签却没有特征行，就没有模型能对其评分；若
    仍将其计入模型缺失，会掩盖模型实际丢失的已提供行。案例研究没有 ``features/financial.parquet``
    时返回 ``None``，调用方会改为只按标签范围衡量。

    **只使用财务面板，不要对 ``features/`` 中的文件取交集。**
    ``load_modeling_dataset`` 通过扫描 ``features/financial.parquet`` 构建设计数据集，并将
    ``features/model_based.parquet`` 左联接到它上面（见 ``utils/modeling.py`` 中的两个
    ``how="left"`` 联接）。因此，财务面板中的键无论是否出现在模型特征面板中，都会保留在数据集中；
    若模型特征缺失，对应列为空，并由每个家族填补。这些行属于实际输入数据，所有模型家族都需要
    对其评分。

    因此，取两个面板的交集会删除模型实际拿到的键，并从**分母**中一并移除：若某家族恰好丢弃
    ``model_based`` 缺少的行，就会被误判为完整。2026-09-09 对已注册面板的测量显示，交集丢弃的
    财务面板键占比为：

        case study                      financial   model_based   intersection   discarded
        sp500_equity_option_analytics     481,184       480,938        378,789      21.28%
        crypto_perps_funding               99,877        98,741         92,125       7.76%
        etfs                              404,500       470,662        404,500       0.00%

    一个用于捕获家族只对横截面三分之二进行评分的门禁，不能用比实际提供给家族的范围窄 21% 的资产
    池作为衡量分母。
    """
    path = Path(case_dir) / "features" / "financial.parquet"
    if not path.is_file():
        return None
    names = pl.scan_parquet(path).collect_schema().names()
    entity = _first_present(names, _ENTITY_ALIASES)
    time_col = _first_present(names, _TIME_ALIASES)
    if entity is None or time_col is None:
        return None
    offered = (
        pl.scan_parquet(path)
        .select(
            pl.col(entity).cast(pl.String).alias("entity"),
            pl.col(time_col).alias("session"),
        )
        .unique()
        .collect()
    )
    return offered.with_columns(_normalize_time(offered.get_column("session")).alias("session"))
