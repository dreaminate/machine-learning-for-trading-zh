"""将已锁定的潜在因子训练规格从验证折重新映射到留出折。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.latent_factors.adapter import (
    _LATENT_MODELS,
    _prepare_expected_keys,
    _resolved_macro_digest,
)

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


def rekey_holdout_spec(
    study: Study,
    spec: dict[str, Any],
    *,
    validation_spec: dict[str, Any],
) -> None:
    """锁定前就地根据留出折重新计算由数据折推导的字段。

    这是 ``case_studies.research.holdout._rekey_holdout_spec`` 分派到的潜在因子钩子，
    其存在原因与线性模型钩子相同：传入的 ``spec`` 已将 CV 替换为推导出的留出折，但
    ``expected_prediction_keys`` 仍描述验证折。若沿用该字段，锁定的清单会被
    ``validate_locked_run`` 拒绝；若将其删除，锁定结果也会因另一原因被拒绝。此钩子出现
    之前，所有潜在因子留出锁都会因 ``NotImplementedError`` 被拒绝，因此
    sp500_equity_option_analytics（所选配置为 ``sae``）无法完成留出流程。

    有两个字段需要重新映射，第二个仅适用于 ``sdf``：

    * ``expected_prediction_keys`` 是资格清单。对留出折自身的行运行验证阶段使用的同一
      ``_prepare_expected_keys`` 函数，以重新计算该清单。需要重新计算而非缩放，是因为
      各时期的资格条件并不一致：在不规则窗口中观测不足的标的会被剔除，且各折被剔除的
      标的可能不同。
    * ``macro_context.resolved_fold_digest``。``sdf`` 根据限定到当前拟合折的宏观面板
      解析该摘要，因此验证折的摘要描述的是不同的面板切片。

    该钩子是必要条件，但并非充分条件。下层的推导器与生产方对留出训练区间的定义并不一致：
    ``build_holdout_cv`` 请求的范围是 2017-01-05..2020-12-16，而覆盖这一范围的第 04 阶段
    数据折始于 2019-01-02，因此 977 个训练日期中只有 495 个得到覆盖；此处会拒绝该运行，
    不会使用一半特征为空的数据拟合。下方的 :func:`holdout_training_floor` 将推导窗口限制
    到制品自身的起始日期，从而解决此问题；现在只有真实存在数据缺口时才会拒绝。

    此处不使用 ``validation_spec``。线性模型钩子需要它，才能根据已记录的数据折重放数据
    推导出的惩罚系数，再信任预设；潜在因子模型不会根据某折自身的训练行推导参数，因此无
    此类内容需要校验。由于分派器会将此参数传给每个模型族，函数签名仍予保留。
    """
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.models import locked_holdout_split
    from case_studies.utils.latent_factors.case_study import load_case_study_context

    computation = spec["computation"]
    model = computation.get("model")
    model_name = str(model.get("class", "")) if isinstance(model, dict) else ""
    if spec.get("family") != "latent_factors" or model_name not in _LATENT_MODELS:
        raise ValueError(
            "the latent-factor holdout hook was handed a specification it does not fit: "
            f"family={spec.get('family')!r} model={model_name!r}"
        )

    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    case = load_case_study_context(
        study.case_study,
        primary_label=label_ref.name,
        max_symbols=0,
        use_macro=model_name == "sdf",
    )
    split = locked_holdout_split(spec, case.dataset, case.date_col, study.case_study)
    _require_holdout_temporal_features(case, split)
    case.splits = [split]

    expected = _prepare_expected_keys(case, model_name)
    computation["expected_prediction_keys"] = {
        "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
        "n_rows": expected.height,
        "n_folds": expected.get_column("fold").n_unique(),
    }

    macro = computation.get("macro_context")
    if model_name == "sdf" and isinstance(macro, dict):
        macro["resolved_fold_digest"] = _resolved_macro_digest(case)


def _require_holdout_temporal_features(case: Any, split: dict[str, Any]) -> None:
    """若基于模型的特征制品未覆盖留出折，则拒绝锁定。

    特征通过 ``(entity, date)`` 连接，因此若留出折不在制品行覆盖范围内，就会连接到错误的折，
    或完全没有匹配行；此时留出评估检验的就不是用于排序的配置选择。不能简单地重新生成制品，
    将该折补进去：锁通过整个文件的 sha256 固定制品，写入该折会改变配置选择所依据的摘要。
    因此需要满足的是覆盖范围检查。
    """
    from case_studies.research.cv import require_fold_scoped_temporal_holdout_coverage

    if case.temporal_by_fold is None or not case.temporal_keys or not case.temporal_feature_names:
        return
    require_fold_scoped_temporal_holdout_coverage(
        split,
        case.temporal_by_fold,
        source_timeline=case.dataset.get_column(case.date_col),
        declared_folds=case.temporal_artifact_splits,
        date_col=case.date_col,
    )


def holdout_training_floor(study: Study, *, validation_spec: dict[str, Any]) -> Any | None:
    """此配置的折级特征实际覆盖到的最早日期。

    ``build_holdout_cv`` 会将留出训练窗口的起点设为最早验证折的起点，以便最终拟合使用尽可能
    长的历史。对潜在因子配置而言，这条规则本身没错，但应用到了不合适的数据范围：基于模型的
    特征按折生成，第 04 阶段以滚动窗口为每折输出数据，因此在留出折将要连接的范围之前，并无
    特征历史。以 sp500_equity_option_analytics 为例，推导器请求从 2017-01-05 开始，而制品
    的留出折始于 2019-01-02；若训练两者之间的日期，就会在 977 个日期中，有 482 个日期使用
    全为空值的列拟合。这并非配置选择所评估的内容，因为每个验证折都使用了完整填充的窗口。

    因此，此函数返回留出折将使用的特征制品自身起始日期，而 ``build_holdout_cv`` 会取两个日期
    中较晚的一个。返回 ``None`` 时不改变原有推导过程；当配置没有折级特征时，就应如此处理。

    此处和 :func:`rekey_holdout_spec` 中都会加载案例研究上下文。这是有意如此，并非遗漏：每个
    案例研究只推导一次锁定结果；在两个分派位置不同的钩子之间传递缓存并无收益，反而会使二者耦合。
    """
    from case_studies.utils.latent_factors.case_study import load_case_study_context

    computation = validation_spec.get("computation") or {}
    model = computation.get("model")
    model_name = str(model.get("class", "")) if isinstance(model, dict) else ""
    if validation_spec.get("family") != "latent_factors" or model_name not in _LATENT_MODELS:
        return None

    folds = ((computation.get("cv") or {}).get("folds")) or []
    if not folds:
        return None
    # 即将由 build_holdout_cv 创建的折 ID；按相同规则推导。
    fold_id = max(int(entry["fold"]) for entry in folds) + 1

    case = load_case_study_context(
        study.case_study,
        primary_label=str(validation_spec.get("label") or ""),
        max_symbols=0,
        use_macro=False,
    )
    if case.temporal_by_fold is None or not case.temporal_keys or not case.temporal_feature_names:
        return None

    import polars as pl

    frame = case.temporal_by_fold
    if isinstance(frame, pl.LazyFrame):
        frame = frame.select(["fold", case.date_col]).collect()
    elif not isinstance(frame, pl.DataFrame):
        frame = pl.from_pandas(frame.loc[:, ["fold", case.date_col]])
    dates = frame.filter(pl.col("fold") == fold_id).get_column(case.date_col)
    # 折缺失并非此钩子拒绝推导的理由。`require_fold_scoped_temporal_holdout
    # _coverage` 会报告具体数值；此处返回 None 即可交由它处理。
    return None if dates.is_empty() else dates.min()
