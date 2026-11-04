from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import time as dt_time
from typing import Any

import pandas as pd
import polars as pl

_FOLD_FIELDS = ("fold", "train_start", "train_end", "val_start", "val_end")


def _validation_folds(validation_spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    computation = validation_spec.get("computation")
    if not isinstance(computation, dict):
        raise ValueError("holdout CV derivation requires a current resolved training specification")
    cv = computation.get("cv")
    if not isinstance(cv, dict):
        raise ValueError("selected training specification has no resolved CV interval")
    folds = cv.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("selected training specification has no resolved validation folds")
    missing = {name for fold in folds for name in _FOLD_FIELDS if name not in fold}
    if missing:
        raise ValueError(f"validation folds are missing boundaries: {sorted(missing)}")
    return [dict(fold) for fold in folds]


def widest_label_buffer(case_study: str, setup: Mapping[str, Any]) -> tuple[str, str]:
    """返回案例研究的标签中声明的最大缓冲区及其所属标签。

    holdout 折只有一个。按折划分的时间特征制品会为每个折 ID 保存一组边界，而折内拟合特征只知道自己的
    ``train_end``；因此，无论之后使用哪个标签拟合模型，折的几何设置都必须一致。这样剩下的问题只有一个：采用哪个缓冲区。

    应采用最大的缓冲区；较小的并非只是更严格，而是不安全。若某折按一天的缓冲区构建，却交给一个 21 天模型，
    该模型训练行的特征就会基于其 ``train_end`` 之后 20 个交易时段的数据拟合——缓冲区本要防止的泄漏，
    现在通过特征而非标签进入。最大缓冲区会让短期限模型承受超出所需的更长间隔，这是保守的方向；
    在已测量的案例研究中，代价是数千个时段中的 20 个。

    标签从 ``labels.primary`` 和 ``labels.variants`` 读取，并通过 :func:`utils.artifact_specs.resolve_label_buffer` 解析；
    因此若标签带有自己的规格制品，该制品中的设置优先于 setup 区块。
    """
    from utils.artifact_specs import resolve_label_buffer, resolve_label_buffer_unit
    from utils.cv_splits import normalize_label_buffer

    labels = setup.get("labels") or {}
    names = [str(labels["primary"])] if labels.get("primary") else []
    names += [str(name) for name in (labels.get("variants") or [])]
    if not names:
        raise ValueError(f"{case_study} declares no labels, so no holdout buffer can be derived")

    widest: tuple[pd.Timedelta, str, str] | None = None
    units: dict[str, str] = {}
    for name in names:
        buffer = resolve_label_buffer(case_study, name, setup)
        if not buffer:
            continue
        units[name] = resolve_label_buffer_unit(case_study, name, setup)
        span = pd.Timedelta(normalize_label_buffer(buffer))
        if widest is None or span > widest[0]:
            widest = (span, str(buffer), name)
    # “最大”通过将已声明时长转换为 timedelta 后比较来确定；只有所有标签按相同单位计数时，这种方法才成立。
    # 21 个交易时段与 21 个日历日并非相同长度，但转换为 timedelta 后会被视为相同，因此混合单位的声明会根据排序顺序
    # 恰好选中某个标签来封存 holdout。此处选择拒绝而不是猜测：目前没有案例研究声明混合单位；若将来出现，
    # 应将它们转换到共同的刻度上比较，而不是继续猜。
    if len(set(units.values())) > 1:
        by_unit = {
            unit: sorted(n for n, u in units.items() if u == unit) for unit in set(units.values())
        }
        raise ValueError(
            f"{case_study} declares buffers in more than one unit ({by_unit}), and the "
            "widest buffer is chosen by comparing them as durations, which a session "
            "count and a calendar span cannot be compared as. Declare one unit for the "
            "case study, or give the holdout seal an explicit buffer."
        )
    if widest is None:
        raise ValueError(
            f"{case_study} declares labels {names} and a buffer for none of them, so the gap "
            "sealing holdout training from the holdout window cannot be derived"
        )
    return widest[1], widest[2]


def _boundary_iso(moment: pd.Timestamp) -> str:
    """按面板实际存储日期的方式呈现折边界。

    午夜边界代表日期；将其写成 `2023-11-29T00:00:00` 会错误地暗示面板还记录了具体时刻。所有日频面板都以 `Date`
    存储日期，而 Polars 将完整的 ISO 日期时间读取为 `Date` 时会得到 null，不会自动截断。因此，这种日期时间格式无法被
    目标读取方重新读入。若边界带有时刻则保留它——`crypto_perps_funding` 和 `nasdaq100_microstructure` 是日内数据，
    其边界不是午夜。
    """
    if moment.time() == dt_time(0, 0):
        return moment.date().isoformat()
    return moment.isoformat()


def _on_panel_clock(moment: pd.Timestamp, zone: Any) -> pd.Timestamp:
    """按面板自身观测所用的时区读取边界。

    ``evaluation.holdout_start`` 是一个日期；只有指定了读取它所依据的时区，日期才对应某个时刻。折边界是从面板取得的时刻，
    所以日内面板会为它们保留时区信息。Pandas 会拒绝比较二者，而不会擅自假定时区，因此推导过程会在计算前抛出
    ``Cannot compare tz-naive and tz-aware timestamps``。所有日频案例研究都未触发此问题，因为它们的面板没有时区信息；
    这也是为什么该问题最先在 ``crypto_perps_funding`` 中出现。

    采用本地化而非时区转换，才能保持声明本来的含义：窗口以案例研究进行交易所用的日历声明，因此 2024-01-01 是该日历中的
    午夜，而不是将 UTC 午夜转换到该时区之后的时间。
    """
    if zone is None or moment.tzinfo is not None:
        return moment
    return moment.tz_localize(zone)


def build_holdout_cv(
    validation_spec: Mapping[str, Any],
    *,
    case_study: str,
    timeline: Sequence[Any],
    label: str | None = None,
    train_start_floor: Any | None = None,
) -> dict[str, Any]:
    """推导一个 holdout 交叉验证区间，用于重新训练选定的验证配置。

    holdout 窗口不可自行选择，而是案例研究在 ``setup.yaml`` 中声明的 ``evaluation.holdout_start`` 和
    ``evaluation.holdout_end``。此处通过 :func:`case_studies.utils.cv_window.canonical_window` 读取，
    以确保本推导与回测截取的窗口一致。执行时，:func:`case_studies.research.models.locked_holdout_split` 会再次检查。

    训练区间是该窗口之前可用的全部历史，即对所有验证折取 ``min(train_start)``，而不是某一折自身的起点。
    :func:`utils.cv_splits.earliest_train_start` 会从各窗口中读取该值；此处调用它而不是重复实现，
    以兼容 ml4t-diagnostic 0.1.4 中折顺序的变化，避免通过列表下标读取时悄悄选错折。

    ``train_start_floor`` 为训练起点设置下限，因为“全部可用历史”描述的是*特征*而非日历。使用按折划分的模型特征拟合的配置，
    无法使用生成这些特征的折之前的历史：第 04 阶段按滚动窗口为每一折生成特征。因此，在 sp500_equity_option_analytics 中，
    推导器请求 2017-01-05 至 2020-12-16 的数据，而制品中的 holdout 折从 2019-01-02 开始，977 个训练日期中只有 495 个
    覆盖在内。若对其余 482 个日期使用空列拟合，就不是当初排名选出的配置——每个验证折都使用了完整的三年窗口——
    因此 holdout 会评估一个从未被选中的估计器。将起点限制在特征生成方的几何范围内，正是正确应用同一规则，而不是与之矛盾：
    取全部可用数据，其中“可用”由特征实际覆盖的范围决定。没有按折划分特征的模型族不提供起点下限，也不受影响。

    训练区间在 holdout 开始前一个标签缓冲区结束，采用验证折所使用的同一缓冲区。该间隔可阻止最后一个训练标签的结果窗口
    延伸到 holdout，从而避免用 holdout 评判的时段来训练 holdout 模型。缓冲区必须明确声明，不能使用默认值：
    未声明缓冲区的案例研究没有依据设置间隔；此处间隔为零会导致泄漏，而非保守选择。
    """
    from case_studies.utils.artifact_digest import value_digest
    from case_studies.utils.causal import embargo_from_buffer, observation_step
    from case_studies.utils.cv_window import canonical_window
    from utils.artifact_specs import (
        load_setup_config,
        resolve_label_horizon,
    )
    from utils.cv_splits import earliest_train_start, normalize_label_buffer

    resolved_label = str(label if label is not None else validation_spec.get("label") or "")
    if not resolved_label:
        raise ValueError("holdout CV derivation requires the label the selection was made on")

    window = canonical_window(case_study, resolved_label, split="holdout")
    if window is None:
        raise ValueError(
            f"{case_study} declares no holdout window for {resolved_label!r}; "
            "evaluation.holdout_start and evaluation.holdout_end must both be set in "
            "config/setup.yaml before the holdout can be derived"
        )
    holdout_start, holdout_end = window

    folds = _validation_folds(validation_spec)
    validation_cv = dict(validation_spec["computation"]["cv"])
    observations = sorted({pd.Timestamp(str(value)) for value in timeline})
    if len(observations) < 2:
        raise ValueError("holdout CV derivation needs at least two observations to measure cadence")
    # 以下每个边界都会与这些观测值比较，因此由它们决定使用哪个时区。此处只解析一次，而不是在每次比较时解析：
    # 折集合和窗口若以不同的时区传入此函数，就必须在同一处协调；否则四个调用点都得各自记住如何协调。
    panel_zone = observations[0].tz
    train_start = _on_panel_clock(earliest_train_start(folds), panel_zone)
    floor_applied = None
    if train_start_floor is not None:
        floor = _on_panel_clock(pd.Timestamp(train_start_floor), panel_zone)
        if floor > train_start:
            # 需要记录，不能悄悄处理：截断会改变训练区间，因此规格的读者必须能看出窗口采用了生成方给出的边界及其原因。
            floor_applied = _boundary_iso(floor)
            train_start = floor

    # 两个解析器都会回退到 setup.yaml 自身的 labels 区块；若没有该区块，对于标签未携带单独规格制品的案例研究，
    # 它们都会返回 None——九个案例研究的主标签都属于这种情况。传入 setup 后才能解析缓冲区。
    setup = load_setup_config(case_study)
    # 使用案例研究中最大的缓冲区，而不是所选标签自身的缓冲区。按折划分的时间制品仅包含一个 holdout 折，
    # 所有标签的 holdout 模型都使用该折中的特征，因此其边界不能依赖标签；只有最大缓冲区能确保任何标签都不发生泄漏。
    # `widest_label_buffer` 负责提供该参数。所选标签仍用于下方的期限检查，此设置按构造即可满足该检查。
    buffer, buffer_label = widest_label_buffer(case_study, setup)
    holdout_open = _on_panel_clock(pd.Timestamp(holdout_start), panel_zone)
    holdout_close = _on_panel_clock(pd.Timestamp(holdout_end), panel_zone)
    # `evaluation.holdout_end` 是一个 DATE；对日内面板而言，日期表示当天的全部时段。解析后它是该日期的午夜，而下游的
    # 每个窗口筛选条件都是 `timestamp <= val_end`，因此最后一个时段会排在这个边界之后，并被排除在 holdout 评估区间外。
    # `utils/modeling.py::_inclusive_end_of` 用纳秒哨兵表达了相同含义；此处使用面板中实际存在的观测值，正如 `train_end`
    # 本身也是观测值，这使折边界能读作两个实际观测时点，而不是一个实际观测时点加一个人为边界。
    #
    # 日频面板按构造不受影响：该日期的最后一个观测值就是午夜，因此扩展条件为假，边界格式也不会改变。这一点很重要，
    # 因为该值包含在计算哈希的折中，移动它会改变每次 holdout 重新拟合登记时使用的训练身份。
    within_close = [value for value in observations if value.date() <= holdout_close.date()]
    if within_close and within_close[-1] > holdout_close:
        holdout_close = within_close[-1]

    # 按观测值计数，并沿面板自身的日期向前回退，绝不按日历时间相减。`utils/cv_splits.py` 已记录过此错误的教训：
    # 将 "21D" 作为 pd.Timedelta 约等于 15 个交易日，而非 21 个，因此按日历时间相减会使最后一个训练标签落入 holdout，
    # 缓冲区因而偏短、没有明显报错，而且表面上看起来正常。`generate_cv_splits` 正是出于这个原因将 D 缓冲区换算为交易日，
    # 因果解析器也按观测值计数。此处是第三处构造同一隔离边界的实现，必须与前两处保持一致。
    # 必须根据面板自身的频率衡量，而不是使用每个单位的默认值。若没有 observed_step，embargo_from_buffer 会假定日频网格，
    # 将 "1M" 解释为 21 个观测值；这对日频面板是正确的，但对 us_firm_characteristics 的月频数据就长了 21 倍，
    # 因为那里每个月就是一个观测值。AGENTS.md 记录了相反方向的例子："24H as one period on an eight-hour panel"。
    cadence = observation_step(pd.DataFrame({"timestamp": observations}))
    # 月份长度并不固定，因此不能除以观测步长，embargo_from_buffer 会拒绝这种换算。它的另一分支使用 periods_per_year；
    # 此处根据同一时间线实际计数，而不是使用假设值：若落入按单位给出的默认值，就会把月频面板中的 "1M" 变成 21 个观测值，
    # 但在月频面板中一个月就是一个观测值。
    span_years = (observations[-1] - observations[0]).days / 365.25
    periods_per_year = max(1, round(len(observations) / span_years)) if span_years > 0 else 1
    try:
        buffer_steps = embargo_from_buffer(buffer, observed_step=cadence)
    except ValueError:
        buffer_steps = embargo_from_buffer(buffer, periods_per_year=periods_per_year)
    if buffer_steps < 1:
        raise ValueError(f"label buffer {buffer!r} leaves no gap before the holdout window")

    # 声明的期限为零——us_firm_characteristics 按收益实现的月份为每行标注日期，因此 "0D" 意味着结果在观测时已经实现，
    # 缓冲区无须覆盖任何后续区间。embargo_from_buffer 会除以该值，所以不能对零调用它，再丢弃返回结果。
    horizon = resolve_label_horizon(case_study, resolved_label, setup)
    if horizon and pd.Timedelta(normalize_label_buffer(horizon)) > pd.Timedelta(0):
        try:
            horizon_steps = embargo_from_buffer(horizon, observed_step=cadence)
        except ValueError:
            horizon_steps = embargo_from_buffer(horizon, periods_per_year=periods_per_year)
        if buffer_steps < horizon_steps:
            raise ValueError(
                f"label buffer {buffer!r} is {buffer_steps} observations, shorter than the "
                f"outcome horizon {horizon!r} at {horizon_steps}, so the last training label "
                "resolves inside the holdout window"
            )

    pre_holdout = [value for value in observations if value < holdout_open]
    if len(pre_holdout) <= buffer_steps:
        raise ValueError(
            f"{case_study} has {len(pre_holdout)} observations before the holdout opens, which "
            f"cannot absorb a {buffer_steps}-observation buffer"
        )
    # 缓冲区表示训练时必须排除的观测值数，因此最后一个保留值位于缓冲区之外一个步长处。
    # `pre_holdout[-buffer_steps]` 是第一个被排除的观测值。
    train_end = pre_holdout[-(buffer_steps + 1)]
    if train_end <= train_start:
        raise ValueError(
            f"{case_study} holdout training interval is empty: history starts "
            f"{train_start.date()} and the buffered boundary is {train_end.date()}"
        )

    fold = {
        "fold": max(int(entry["fold"]) for entry in folds) + 1,
        "train_start": _boundary_iso(train_start),
        "train_end": _boundary_iso(train_end),
        "val_start": _boundary_iso(holdout_open),
        "val_end": _boundary_iso(holdout_close),
    }
    identity = value_digest(pl.DataFrame([fold]))
    if identity == validation_cv.get("identity"):
        raise ValueError("derived holdout CV is identical to the selected validation CV")
    return {
        "folds": [fold],
        "identity": identity,
        "split": "holdout",
        "request": {
            "source": "case_study_holdout",
            "label_buffer": str(buffer),
            "label_buffer_label": buffer_label,
            "label_buffer_steps": buffer_steps,
            "observation_cadence": str(cadence),
            "periods_per_year": periods_per_year,
            "holdout_window": [str(holdout_start), str(holdout_end)],
            # 只有边界实际移动时才写入此字段；这样不需要截断的规格，其哈希与此字段出现之前完全相同，已登记身份也不会改变。
            **({"train_start_floor": floor_applied} if floor_applied else {}),
        },
    }


def build_holdout_training_spec(
    study: Any,
    validation_spec: Mapping[str, Any],
    *,
    timeline: Sequence[Any],
    case_study: str | None = None,
) -> dict[str, Any]:
    """将一个验证训练规格重新编入推导出的 holdout 折。

    三个步骤必须按以下顺序一起完成，而且每一步都会按自身规则拒绝不合要求的输入：根据案例研究声明的窗口推导 holdout 区间；
    根据模型族特征实际覆盖的范围限定训练起点；重新计算解析器按验证折推导的字段。若只做其中两个步骤，会得到看似完整却
    拟合错误估计器的规格——例如仍描述验证折的清单，或有一半训练区间没有特征。因此，这三个步骤由一次调用完成，
    而不是交由调用方分别组合。

    holdout 拟合就是一次计算。案例研究要运行多少次由读者决定，不由本模块规定：holdout Notebook 与其他阶段一样可以重新运行；
    若发现结果有误，就删除并重新生成，而不应把它视为已经消耗、不能再用的结果。

    返回一个新规格；不会修改 ``validation_spec``。
    """
    holdout_spec = deepcopy(dict(validation_spec))
    holdout_spec["computation"]["cv"] = build_holdout_cv(
        validation_spec,
        case_study=str(case_study if case_study is not None else study.case_study),
        timeline=timeline,
        train_start_floor=_holdout_training_floor(study, validation_spec),
    )
    _rekey_holdout_spec(study, holdout_spec, dict(validation_spec))
    return holdout_spec


# 这些字段由解析器在运行时根据数据按折推导。它们描述的是验证折集合，而 `validate_locked_model_run` 要求将其重新关联到
# holdout 折：若缺少 `expected_prediction_keys`，`validate_locked_expected_keys` 会抛出 "no eligibility manifest"；
# 若该字段描述了不同的数据框，则会抛出 "eligibility mismatch"。因此，沿用或删除这些字段都不正确——前者会悄悄生成错误规格，
# 后者会在执行时明确失败。
#
# 下方的 `_rekey_holdout_spec` 会重新计算这些字段，并按模型族分派，因为每个模型族都根据自己的规则和训练行推导它们。
# `CVSpec` 不适合承载这些字段：它包含 `holdout_start`/`holdout_end`，但 `resolve()` 会将它们传给 `generate_cv_splits`，
# 作为封存验证区间的边界；因此该函数会选出验证折，无法生成 holdout 折。这就是此处需要单独推导该折的原因。
#
# 公开此常量，是因为 `utils/strategy_analysis._refit_comparable` 会读取它。该函数判断 holdout 运行是否为验证运行的重新拟合，
# 因此必须且只能跳过这里列出的字段。此前它分成两处声明：手写的豁免列表只匹配了三项中的两项，导致此处要求
# `macro_context.resolved_fold_digest` 改变，而另一处又要求它不得改变。cme_futures 的 holdout `723a305604bb` 因此被
# 自身的沿袭检查拒绝；除此之外，它的特征制品、特征名称和标签制品都与验证运行完全相同。
#
# 每个条目都是（容器，字段）。"computation" 指计算映射本身；其他值则指该映射内部的子映射。
FOLD_DERIVED_FIELDS = (
    ("computation", "expected_prediction_keys"),
    ("model", "effective_params_by_fold"),
    ("macro_context", "resolved_fold_digest"),
)


def _holdout_training_floor(study: Any, validation_spec: Mapping[str, Any]) -> Any | None:
    """询问模型族的特征实际覆盖到多早；若没有范围下限，则返回 None。

    与 ``_rekey_holdout_spec`` 一样，通过 ``_family_module`` 分派。对大多数模型族而言，没有下限是正常结果，并非错误：
    若某配置的特征定义在整个面板上，就不存在起点下限；返回 None 会让推导过程保持原样。只有特征按折划分的模型族才能回答，
    因为只有它知道哪个制品包含这些特征。
    """
    from .models import _family_module

    hook = getattr(_family_module(validation_spec.get("family")), "holdout_training_floor", None)
    return None if hook is None else hook(study, validation_spec=validation_spec)


def _rekey_holdout_spec(study: Any, spec: dict[str, Any], validation_spec: dict[str, Any]) -> None:
    """为 holdout 折重新计算按折推导的字段；若无法执行，则在错误中指出模型族。

    这些字段因模型族而异——每个模型族都根据自身规则和训练行推导它们——因此此处与 ``reconstruct_locked_request`` 和
    ``validate_locked_run`` 一样，通过 ``_family_module`` 分派。尚未实现此钩子的模型族仍会拒绝请求，但现在由该模型族
    自行拒绝，而不是一次代表所有模型族拒绝。
    """
    from .models import _family_module

    family = spec.get("family")
    module = _family_module(family)
    hook = getattr(module, "rekey_holdout_spec", None)
    if hook is None:
        raise NotImplementedError(
            f"the {family!r} family cannot yet re-key a validation training spec to the holdout "
            "fold, so no holdout fit can be built for it. Implementing it means recomputing this "
            "family's fold-derived fields against the derived holdout fold - the eligibility "
            "manifest from the dataset, and any parameter the family resolves from a fold's own "
            "training rows - by the same rule that produced the recorded validation values. See "
            "`rekey_holdout_spec` in case_studies/utils/linear.py."
        )
    hook(study, spec, validation_spec=validation_spec)
    _require_holdout_keyed_fields(spec)


def _require_holdout_keyed_fields(spec: dict[str, Any]) -> None:
    """检查重新关联的字段描述的是 holdout 折，而不是验证折。

    如果钩子没有重新计算就返回，或者针对错误的切分重新计算，字段看似存在却是错误的；无论如何，训练身份都会基于这些字段登记。
    因此，此处检查字段结构而不是直接信任它们：必须且只能有一个折，而且它必须是推导出的 holdout 交叉验证所指定的折。
    """
    computation = spec["computation"]
    cv = computation.get("cv")
    if not isinstance(cv, dict):
        raise ValueError("holdout spec has no resolved CV")
    # `locked_holdout_split` 接受两种形式：明确包含单个折的列表，或直接将这一个折的边界放在 CV 记录中的扁平形式。
    folds = cv.get("folds")
    if folds is None:
        fold_id = str(int(cv.get("fold", 0)))
    elif isinstance(folds, list) and len(folds) == 1:
        fold_id = str(int(folds[0]["fold"]))
    else:
        raise ValueError("holdout spec must carry exactly one resolved fold")

    manifest = computation.get("expected_prediction_keys")
    if not isinstance(manifest, dict) or manifest.get("n_folds") != 1:
        raise ValueError(f"holdout eligibility manifest was not re-keyed to one fold: {manifest!r}")

    model = computation.get("model")
    if isinstance(model, dict) and "effective_params_by_fold" in model:
        keys = set(model["effective_params_by_fold"])
        if keys != {fold_id}:
            raise ValueError(
                f"holdout parameters are keyed to {sorted(keys)}, not the holdout fold "
                f"{fold_id!r}; they still describe the validation folds"
            )

    task = computation.get("task")
    if isinstance(task, dict):
        imbalance = task.get("imbalance")
        if isinstance(imbalance, dict) and "effective_class_weights_by_fold" in imbalance:
            keys = set(imbalance["effective_class_weights_by_fold"])
            if keys != {fold_id}:
                raise ValueError(
                    f"holdout class weights are keyed to {sorted(keys)}, not the holdout fold "
                    f"{fold_id!r}"
                )
