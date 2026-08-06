"""第 11 章及后续 notebook 共用的建模基础设施。

主要接口：
- ``load_modeling_dataset()``：加载并连接金融特征、时序特征与标签，识别 schema；
- ``load_configs()``：根据标签 YAML 与 preset 加载模型配置；
- ``prepare_cv_folds()``：将数据预处理为 train/validation fold，包括插补和标准化；
- ``ModelingDataset``：保存连接后数据及已识别 schema 的容器。

横截面 IC 由库函数计算：直接向
``ml4t.diagnostic.metrics.cross_sectional_ic`` 传入包含
(date, symbol, y_true, y_pred) 的 Polars DataFrame。

用法：
    from utils.modeling import load_modeling_dataset, load_configs, prepare_cv_folds

    mds = load_modeling_dataset("etfs", "fwd_ret_21d")
    configs = load_configs("etfs", "fwd_ret_21d", family="linear")
    folds = prepare_cv_folds(mds.dataset.to_pandas(), mds.splits, ...)
"""

from __future__ import annotations

import os
import random
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.artifact_specs import (
    load_feature_spec,
    load_label_spec,
    resolve_label_buffer,
    resolve_market_semantics,
    resolve_storage_path,
)
from utils.cv_splits import generate_cv_splits, make_wf_config

RANDOM_SEED = 42


def seed_everything(seed: int = RANDOM_SEED) -> None:
    """设置全部随机种子，保证 CPU 与 GPU 计算可复现。

    必须在任何随机操作之前调用。若要求逐 fold 可复现，应在每个 fold 开始时再次调用：
    ``seed_everything(RANDOM_SEED + fold_id)``.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # 仅使用 sklearn/NumPy 的模型（PCA、IPCA）不需要 torch


from utils.paths import get_case_study_dir

# 标识字段，不作为特征
ID_COLS = {
    "date",
    "timestamp",
    "asset",
    "symbol",
    "stock_id",
    "product",
    "position",
    "instrument_id",
}

# 可能造成泄漏或由其他字段合成的元数据字段，不作为独立特征
META_LEAK = {
    "underlying_price",
    "instr_mid",
    "instr_bid",
    "instr_ask",
    "ls_signal",
    "risk_adj_score",
}


@dataclass
class ModelingDataset:
    """保存完整连接后的建模数据及已识别 schema。"""

    dataset: pl.DataFrame
    feature_names: list[str]
    label_col: str
    date_col: str
    entity_cols: list[str]
    join_cols: list[str]
    splits: list[dict[str, Any]]
    label_buffer: str
    cv_config: Any = None  # 可选 WalkForwardConfig，避免强制 import 依赖
    task_type: str = "regression"  # "regression" 或 "classification"
    num_classes: int = 0  # 回归为 0，分类为 2 或更大
    class_values: list = field(default_factory=list)  # 分类标签已排序的唯一值
    temporal_by_fold: pd.DataFrame | None = None  # 逐 fold 时序特征，含 fold 字段
    temporal_keys: list[str] = field(default_factory=list)  # 时序特征 join key
    temporal_feature_names: list[str] = field(default_factory=list)  # 时序特征字段名
    # 分类预测用于评分的连续收益标签；回归标签对应 None。设置后，该字段位于
    # ``dataset`` 中，下游 IC 必须基于它计算，不能使用二元 ``label_col``。
    eval_label_col: str | None = None


# ---------------------------------------------------------------------------
# CV 与评估协议配置
# ---------------------------------------------------------------------------


@dataclass
class WalkForwardConfig:
    """walk-forward 交叉验证配置。

    与 ``ml4t.diagnostic.splitters.WalkForwardCV`` 兼容。
    """

    n_splits: int
    train_size: str
    test_size: str
    embargo_td: str
    label_horizon: str
    timestamp_col: str = "timestamp"
    calendar_id: str | None = None
    test_start: str | None = None
    test_end: str | None = None

    def model_dump(self) -> dict:
        """以字典形式返回字段，接口兼容 Pydantic。"""
        from dataclasses import asdict

        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        """将配置序列化为 JSON 文件，接口兼容 Pydantic。"""
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.model_dump(), f, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> WalkForwardConfig:
        """从 JSON 文件反序列化配置。"""
        import json

        with open(path) as f:
            data = json.load(f)
        return cls(**data)


def load_protocol(case_study_id: str) -> dict:
    """从 ``config/setup.yaml`` 加载评估协议。

    返回包含 n_splits、train_size、test_size、holdout、leakage_guards、
    calendar 的字典。
    """
    path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    if not path.exists():
        msg = f"Setup not found: {path}"
        raise FileNotFoundError(msg)

    with open(path) as f:
        setup = yaml.safe_load(f)

    ev = setup.get("evaluation", {})
    labels = setup.get("labels", {})
    market_semantics = resolve_market_semantics(case_study_id, setup)

    protocol = {
        "n_splits": ev.get("n_splits", 5),
        "train_size": ev.get("train_size", "5Y"),
        "test_size": ev.get("val_size", "1Y"),
        "step_size": ev.get("step_size", "1Y"),
        "calendar": market_semantics.get("calendar") or ev.get("calendar", "NYSE"),
        "holdout": {
            "start": ev.get("holdout_start"),
            "end": ev.get("holdout_end"),
        },
        "leakage_guards": {},
    }

    # 从 buffer 字符串解析标签 horizon，例如 "21D"、"8h"、"15T"、"60m"、"1M"
    buffer = labels.get("buffer", "21D")
    if buffer.endswith("D"):
        protocol["leakage_guards"]["label_horizon_days"] = int(buffer[:-1])
    elif buffer.endswith(("h", "H")):
        protocol["leakage_guards"]["label_horizon_hours"] = int(buffer[:-1])
    elif buffer.endswith(("T",)) or (buffer.endswith("m") and not buffer.endswith("M")):
        protocol["leakage_guards"]["label_horizon_minutes"] = int(buffer[:-1])
    elif buffer.endswith("M"):
        # 月频期限近似为 30 个日历日。pd.Timedelta 将 'M' 视为含义不明确；
        # 若要原生支持日历月 duration，需要在 ml4t-diagnostic 中修复，
        # 参见 ml4t-diagnostic-dev/bugs/。
        protocol["leakage_guards"]["label_horizon_days"] = int(buffer[:-1]) * 30

    return protocol


def _label_horizon_to_iso(leakage_guards: dict) -> str:
    """将标签 horizon 转换为 ISO 8601 duration 字符串。"""
    if "label_horizon_days" in leakage_guards:
        return f"P{leakage_guards['label_horizon_days']}D"
    if "label_horizon_hours" in leakage_guards:
        return f"PT{leakage_guards['label_horizon_hours']}H"
    if "label_horizon_minutes" in leakage_guards:
        return f"PT{leakage_guards['label_horizon_minutes']}M"
    return "P0D"


def get_cv_config(case_study_id: str) -> WalkForwardConfig:
    """从案例 ``setup.yaml`` 加载 walk-forward CV 配置。

    这是 CV 配置的统一入口，读取
    ``case_studies/{id}/config/setup.yaml``。
    """
    protocol = load_protocol(case_study_id)
    embargo = _label_horizon_to_iso(protocol.get("leakage_guards", {}))
    holdout = protocol.get("holdout", {})

    return WalkForwardConfig(
        n_splits=protocol["n_splits"],
        train_size=protocol["train_size"],
        test_size=protocol["test_size"],
        embargo_td=embargo,
        label_horizon=embargo,
        calendar_id=protocol.get("calendar", "NYSE"),
        test_start=str(holdout["start"]) if holdout.get("start") else None,
        test_end=str(holdout["end"]) if holdout.get("end") else None,
    )


# 分类标签前缀
_CLASSIFICATION_PREFIXES = ("fwd_dir_", "fwd_class_", "fwd_tb_", "fwd_carry_")


def detect_label_type(label_col: str, label_series: pl.Series) -> tuple[str, int, list]:
    """根据标签名称与取值识别回归或分类任务。

    返回 ``(task_type, num_classes, class_values)``：
    - task_type：``"regression"`` 或 ``"classification"``；
    - num_classes：回归任务为 0，分类任务为 2 或更大；
    - class_values：分类标签的已排序唯一值；回归任务为空列表。
    """
    is_classification = any(label_col.startswith(p) for p in _CLASSIFICATION_PREFIXES)

    # 整数类型且唯一值较少时也识别为分类任务
    if not is_classification and label_series.dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
        if label_series.drop_nulls().n_unique() <= 10:
            is_classification = True

    if not is_classification:
        return "regression", 0, []

    unique_vals = sorted(label_series.drop_nulls().unique().to_list())
    return "classification", len(unique_vals), unique_vals


def get_classification_eval_label(case_study_id: str, label: str) -> str:
    """返回分类标签所依据的连续收益标签。

    分类预测可以是概率或类别期望值，评分时必须与底层连续收益比较，不能直接与
    二元或多类别标签比较。正确的 IC 为
    ``Spearman(score, fwd_continuous_return)``；若计算
    ``Spearman(score, binary_label)``，结果会退化为 ``2·(AUC - 0.5)``。

    映射按案例声明在 ``config/setup.yaml`` 的
    ``labels.classification_eval_label`` 下。运行时不进行推断，每个分类标签必须
    显式登记。

    参数
    ----------
    case_study_id : str
        案例标识，例如 ``"us_firm_characteristics"``。
    label : str
        分类标签名称，例如 ``"fwd_class_1m"``。

    返回
    -------
    str
        连续收益标签名称，例如 ``"fwd_ret_1m"``。

    异常
    ------
    KeyError
        ``setup.yaml`` 中缺少 ``labels.classification_eval_label[label]`` 时抛出。
    """
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    mapping = (setup.get("labels") or {}).get("classification_eval_label") or {}
    if label not in mapping:
        raise KeyError(
            f"labels.classification_eval_label[{label!r}] not declared in "
            f"case_studies/{case_study_id}/config/setup.yaml. Add an entry mapping "
            f"the binary/categorical label to its source continuous-return label "
            f"(e.g., {label}: fwd_ret_1m). IC for classification predictions is "
            f"computed against the continuous return — there is no silent fallback."
        )
    return str(mapping[label])


def load_modeling_dataset(
    case_study_id: str,
    primary_label: str,
    max_symbols: int = 0,
    symbols: list[str] | None = None,
) -> ModelingDataset:
    """加载并连接案例的金融特征、时序特征与标签。

    这是第 11 章及后续所有建模 notebook 的标准数据入口，负责识别 schema，
    包括 date 与 timestamp、asset 与 stock_id 或 product，转换时序 join key 类型，
    并按需缩减标的池。

    参数
    ----------
    case_study_id : str
        案例标识，例如 ``"etfs"``、``"crypto_perps_funding"``。
    primary_label : str
        标签文件名主体，例如 ``"fwd_ret_21d"``。
    max_symbols : int, default 0
        为快速开发缩减标的池；0 表示使用全部标的。
    symbols : list of str, optional
        显式标的白名单。提供后，标的池限定为该列表与实际可用标的的交集，并忽略
        ``max_symbols``。测试使用该参数固定一个确认存在于精简测试数据中的小型
        标的池，例如 Darts 的基础收益序列；若使用 ``max_symbols`` 按历史长度排序，
        可能选到抽样数据集中不存在的标的。

    返回
    -------
    ModelingDataset
        包含连接后数据、已识别 schema 和 CV splits 的容器。
    """
    case_dir = get_case_study_dir(case_study_id)
    financial_spec = load_feature_spec(case_study_id, "financial")
    temporal_spec = load_feature_spec(case_study_id, "model_based")
    label_spec = load_label_spec(case_study_id, primary_label)

    # 加载前检查所需文件
    features_path = resolve_storage_path(
        case_study_id, financial_spec, "features/financial.parquet"
    )
    label_path = resolve_storage_path(case_study_id, label_spec, f"labels/{primary_label}.parquet")

    missing = []
    if not features_path.exists():
        missing.append(("features/financial.parquet", "03_financial_features"))
    if not label_path.exists():
        missing.append((f"labels/{primary_label}.parquet", "02_labels"))
    if not (case_dir / "config" / "setup.yaml").exists():
        missing.append(("config/setup.yaml", None))

    if missing:
        print(f"\n  Missing prerequisites for '{case_study_id}' modeling:\n")
        for path, producer in missing:
            if producer is None:
                print(f"    {path}  (canonical hand-curated file — ensure committed)")
            else:
                print(f"    {path}  (run {producer}.py first)")
        first_producer = next((p for _, p in missing if p is not None), None)
        if first_producer is not None:
            print("\n  Example:")
            print(f"    uv run python case_studies/{case_study_id}/{first_producer}.py\n")
        raise FileNotFoundError(
            f"Missing prerequisites for '{case_study_id}': " + ", ".join(p for p, _ in missing)
        )

    # 加载工件
    features = pl.read_parquet(features_path)

    temporal_path = resolve_storage_path(
        case_study_id, temporal_spec, "features/model_based.parquet"
    )
    temporal = pl.read_parquet(temporal_path) if temporal_path.exists() else None

    labels = pl.read_parquet(label_path)

    # 自动识别标签字段，即标签文件中的非 ID 字段
    label_col = [c for c in labels.columns if c not in ID_COLS][0]

    # 从特征数据识别日期字段
    feature_keys = sorted(set(features.columns) & ID_COLS)
    date_col = "timestamp" if "timestamp" in feature_keys else "date"
    alt_date = "timestamp" if date_col == "date" else "date"

    # 统一各 DataFrame 的日期字段名
    if alt_date in labels.columns and date_col not in labels.columns:
        labels = labels.rename({alt_date: date_col})
    if temporal is not None and alt_date in temporal.columns and date_col not in temporal.columns:
        temporal = temporal.rename({alt_date: date_col})

    # 识别 join 字段
    label_keys = sorted(set(labels.columns) & ID_COLS)
    join_cols = sorted(set(feature_keys) & set(label_keys))
    entity_cols = [c for c in join_cols if c != date_col]

    # 排除常量 entity 字段，例如 instrument_id='straddle_30d_atm'。此类字段会把
    # 所有观测折叠到同一组，导致横截面 IC 无法计算。注意：join_cols 仍保留全部
    # 共享 ID 字段以保证连接完整性；只有供 IC 计算的 entity_cols 单独筛选。
    entity_cols = [c for c in entity_cols if features[c].n_unique() > 1]

    # 按 cardinality 降序排列，使唯一值最多的主要 entity 位于首位。下游使用
    # entity_cols[0] 计算 IC 时该顺序很重要，例如 CME futures 中 product 有
    # 30 个取值，而 position 只有 3 个。
    entity_cols = sorted(entity_cols, key=lambda c: features[c].n_unique(), reverse=True)

    # 以 left join 连接金融特征与时序特征，保留全部金融特征记录
    temporal_by_fold_pd = None
    _temporal_keys = []
    _temporal_feature_names = []

    if temporal is not None:
        _temporal_keys = sorted(set(temporal.columns) & set(feature_keys))
        casts = {
            k: features.schema[k]
            for k in _temporal_keys
            if temporal.schema[k] != features.schema[k]
        }
        if casts:
            temporal = temporal.cast(casts)

        if "fold" in temporal.columns:
            # 对逐 fold 时序特征，先连接 fold 0 作为 schema 占位，并保存完整逐 fold
            # 数据，供能够识别 fold 的预处理函数使用。
            _temporal_feature_names = [
                c for c in temporal.columns if c not in set(_temporal_keys) | {"fold"}
            ]
            fold_ids = sorted(temporal["fold"].unique().to_list())
            placeholder_fold = fold_ids[0]
            placeholder = temporal.filter(pl.col("fold") == placeholder_fold).drop("fold")
            placeholder_dedup = placeholder.unique(subset=_temporal_keys, keep="last")
            dataset = features.join(placeholder_dedup, on=_temporal_keys, how="left", suffix="_t")
            del placeholder, placeholder_dedup

            # 转换为 pandas，供 fold 预处理函数使用
            temporal_by_fold_pd = temporal.to_pandas()
        else:
            # 兼容旧版单一特征集，直接连接
            temporal_dedup = temporal.unique(subset=_temporal_keys, keep="last")
            dataset = features.join(temporal_dedup, on=_temporal_keys, how="left", suffix="_t")
            del temporal_dedup
    else:
        dataset = features

    # 与标签执行 inner join，删除没有标签的记录
    dataset = dataset.join(labels, on=join_cols, how="inner")

    # 删除意外进入结果的元数据字段
    drop_cols = [c for c in dataset.columns if c in META_LEAK]
    if drop_cols:
        dataset = dataset.drop(drop_cols)

    # 按需缩减标的池
    if symbols and entity_cols:
        primary_entity = entity_cols[0]
        dataset = dataset.filter(pl.col(primary_entity).is_in(list(symbols)))
    elif max_symbols > 0 and entity_cols:
        primary_entity = entity_cols[0]
        top = dataset.group_by(primary_entity).len().sort("len", descending=True).head(max_symbols)
        dataset = dataset.filter(pl.col(primary_entity).is_in(top[primary_entity]))

    # 除 ID 与标签之外的字段均作为特征候选
    feature_names = [c for c in dataset.columns if c not in ID_COLS and c != label_col]

    # CV splits：从 setup.yaml 显式读取 buffer，以支持非标准标签
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    label_buffer = resolve_label_buffer(case_study_id, primary_label, setup)
    if not label_buffer:
        raise ValueError(
            f"No explicit label buffer found for '{primary_label}' in "
            f"case_studies/{case_study_id}/config/setup.yaml. "
            f"Add buffer to labels.buffer (primary) or labels.variant_buffers (variants)."
        )
    splits = generate_cv_splits(
        dataset,
        case_study_id=case_study_id,
        label_buffer=label_buffer,
        date_col=date_col,
    )

    # 供库集成使用的 WalkForwardConfig。将月频 buffer 换算为天，
    # 因为 pd.Timedelta 将 'M' 视为含义不明确。
    wf_horizon = label_buffer
    if wf_horizon and wf_horizon.endswith("M") and wf_horizon[:-1].isdigit():
        wf_horizon = f"{int(wf_horizon[:-1]) * 30}D"
    try:
        cv_config = make_wf_config(case_study_id, label_horizon=wf_horizon, date_col=date_col)
    except Exception as exc:
        warnings.warn(f"WalkForwardConfig creation failed for {case_study_id}: {exc}", stacklevel=2)
        cv_config = None

    # 识别标签任务类型：回归或分类
    task_type, num_classes, class_values = detect_label_type(label_col, dataset[label_col])

    # 分类标签需同时加载其来源连续收益标签，使 IC 相对于收益而非二元目标计算。
    eval_label_col: str | None = None
    if task_type == "classification":
        eval_label_col = get_classification_eval_label(case_study_id, label_col)
        eval_label_path = resolve_storage_path(
            case_study_id,
            load_label_spec(case_study_id, eval_label_col),
            f"labels/{eval_label_col}.parquet",
        )
        if not eval_label_path.exists():
            raise FileNotFoundError(
                f"Eval label parquet missing for classification label {label_col!r}: "
                f"expected {eval_label_path}. Generate it via 02_labels.py or update "
                f"labels.classification_eval_label[{label_col}] in setup.yaml."
            )
        eval_labels = pl.read_parquet(eval_label_path)
        # 按需统一日期字段名
        if alt_date in eval_labels.columns and date_col not in eval_labels.columns:
            eval_labels = eval_labels.rename({alt_date: date_col})
        # 按相同 join_cols 对评估字段执行 inner join，删除缺少评估值的记录
        eval_join_cols = sorted(set(eval_labels.columns) & set(dataset.columns) & ID_COLS)
        eval_labels = eval_labels.select([*eval_join_cols, eval_label_col])
        dataset = dataset.join(eval_labels, on=eval_join_cols, how="left")
        # 刷新 feature_names，避免将评估标签字段作为特征
        feature_names = [
            c for c in dataset.columns if c not in ID_COLS and c not in {label_col, eval_label_col}
        ]

    return ModelingDataset(
        dataset=dataset,
        feature_names=feature_names,
        label_col=label_col,
        date_col=date_col,
        entity_cols=entity_cols,
        join_cols=join_cols,
        splits=splits,
        label_buffer=label_buffer,
        cv_config=cv_config,
        task_type=task_type,
        num_classes=num_classes,
        class_values=class_values,
        temporal_by_fold=temporal_by_fold_pd,
        temporal_keys=_temporal_keys,
        temporal_feature_names=_temporal_feature_names,
        eval_label_col=eval_label_col,
    )


def append_holdout_fold_if_needed(
    mds: ModelingDataset,
    prediction_split: str,
    case_study_id: str,
) -> None:
    """当 ``prediction_split=='holdout'`` 时向 ``mds.splits`` 追加 holdout fold。

    该逻辑沿用 ``case_studies/etfs/04_model_based_features.py`` 第 109-116 行的
    参考模式：训练区间从第一个 CV fold 的 ``train_start`` 延伸到
    ``holdout_start``，验证区间为 ``[holdout_start, holdout_end]``。合并后的区间
    作为第 N+1 个 fold，使下游迭代 ``mds.splits`` 时，无需修改训练循环即可为每个
    (training run, config) 组合生成一份 holdout 预测集。

    函数具有幂等性：若最后一个 fold 已覆盖 holdout 窗口，即 val_end 与
    setup.yaml 的 holdout_end 相同，则不再追加。

    使用场景：v4 sweep 计划 Session 4 中，Nasdaq-100 v4 只为胜出模型重新生成
    holdout。validation sweep 保持 ``prediction_split='validation'``，不追加
    holdout fold；最终单次重训练使用 ``prediction_split='holdout'``。
    """
    if prediction_split != "holdout":
        return
    if not mds.splits:
        msg = (
            "ModelingDataset.splits is empty; cannot derive train_start for "
            "the holdout fold. Verify that load_modeling_dataset produced "
            "at least one CV fold for this case study."
        )
        raise RuntimeError(msg)
    path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    with open(path) as f:
        setup = yaml.safe_load(f)
    ev = setup.get("evaluation", {})
    holdout_start = str(ev.get("holdout_start", "")).strip()
    holdout_end = str(ev.get("holdout_end", "")).strip()
    if not holdout_start or not holdout_end:
        msg = (
            f"setup.yaml::evaluation.holdout_start/holdout_end missing for "
            f"case_studies/{case_study_id}; cannot append holdout fold."
        )
        raise KeyError(msg)
    # 使用 pd.Timestamp 边界，以匹配 generate_cv_splits 保存的 train/val
    # start/end 类型。混用原始字符串与 Timestamp 会使下方幂等性检查始终不匹配，
    # 因为 str(Timestamp) 不等于 YAML 字符串，并可能在 pandas 筛选路径触发
    # tz-naive 与 tz-aware 比较。
    ho_start_ts = pd.Timestamp(holdout_start)
    ho_end_ts = pd.Timestamp(holdout_end)
    trailing = mds.splits[-1]
    if (
        trailing.get("val_end") is not None
        and pd.Timestamp(trailing.get("val_end")) == ho_end_ts
        and pd.Timestamp(trailing.get("val_start")) == ho_start_ts
    ):
        return  # 已覆盖该区间
    holdout_fold = {
        "fold": len(mds.splits),
        "train_start": pd.Timestamp(mds.splits[0]["train_start"]),
        "train_end": ho_start_ts,
        "val_start": ho_start_ts,
        "val_end": ho_end_ts,
    }
    mds.splits.append(holdout_fold)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


class ConfigError(Exception):
    """模型配置加载或实例化失败时抛出。"""


# 模型类型目录到 family 的映射
_MODEL_TYPE_TO_FAMILY: dict[str, str] = {
    "ols": "linear",
    "ridge": "linear",
    "lasso": "linear",
    "elastic_net": "linear",
    "logistic": "linear",
    "lgb": "gbm",
    "lstm": "deep_learning",
    "tcn": "deep_learning",
    "tsmixer": "deep_learning",
    "nlinear": "deep_learning",
    "nbeats": "deep_learning",
    "patchtst": "deep_learning",
    "tabm": "tabular_dl",
    "pca": "latent_factors",
    "ipca": "latent_factors",
    "cae": "latent_factors",
    "sae": "latent_factors",
    "sdf": "latent_factors",
    "dml": "causal_dml",
}

# 模型类型目录到 library 的映射
_MODEL_TYPE_TO_LIBRARY: dict[str, str] = {
    "ols": "sklearn",
    "ridge": "sklearn",
    "lasso": "sklearn",
    "elastic_net": "sklearn",
    "logistic": "sklearn",
    "lgb": "lightgbm",
    "lstm": "pytorch",
    "tcn": "pytorch",
    "tsmixer": "pytorch",
    "nlinear": "pytorch",
    "nbeats": "darts",
    "patchtst": "pytorch",
    "tabm": "tabm",
    "pca": "sklearn",
    "ipca": "sklearn",
    "cae": "pytorch",
    "sae": "pytorch",
    "sdf": "pytorch",
    "dml": "causal_ml",
}

# 覆盖目录默认 library 的配置名称
_CONFIG_LIBRARY_OVERRIDES: dict[str, str] = {
    "tabpfn": "tabpfn",
    "tsmixer": "darts",
}


def _enrich_config(preset: dict, preset_path: Path) -> dict:
    """根据文件路径补充 config_name、family 与 library。

    这些字段过去写在 YAML 中，现在可直接从文件位置
    ``config/{model_type}/{config_name}.yaml`` 推导。
    """
    config_name = preset_path.stem
    model_type = preset_path.parent.name
    preset["config_name"] = config_name
    preset.setdefault("family", _MODEL_TYPE_TO_FAMILY.get(model_type, model_type))
    preset.setdefault(
        "library",
        _CONFIG_LIBRARY_OVERRIDES.get(config_name, _MODEL_TYPE_TO_LIBRARY.get(model_type, "")),
    )
    return preset


def _find_preset(config_root: Path, name: str) -> Path | None:
    """在所有 config/{model_type}/ 子目录中查找 preset YAML。"""
    matches = list(config_root.glob(f"*/{name}.yaml"))
    return matches[0] if matches else None


def load_configs(
    case_study_id: str,
    label: str,
    family: str,
) -> list[dict[str, Any]]:
    """加载指定标签与模型族的模型配置。

    先读取训练菜单文件，例如 ``config/training/fwd_ret_21d.yaml``，取得该模型族的
    配置名称列表，再从 ``case_studies/config/{model_type}/{config_name}.yaml``
    加载各项 preset。

    参数
    ----------
    case_study_id : str
        案例标识，例如 ``"etfs"``。
    label : str
        标签名称，例如 ``"fwd_ret_21d"``，必须对应 ``config/training/`` 中的
        YAML 文件。
    family : str
        模型族，例如 ``"linear"``、``"gbm"``、``"deep_learning"``。

    返回
    -------
    list[dict]
        字典列表，每项包含 config_name、family、library、model_class、params。

    异常
    ------
    ConfigError
        训练菜单文件或其引用的 preset 缺失时抛出。
    """
    case_dir = get_case_study_dir(case_study_id)
    label_config_path = case_dir / "config" / "training" / f"{label}.yaml"

    if not label_config_path.exists():
        raise ConfigError(
            f"No training config file found: {label_config_path}\n"
            f"Create it with the config names you want to run.\n"
            f"See case_studies/config/ for available presets."
        )

    label_config = yaml.safe_load(label_config_path.read_text())
    config_names = label_config.get(family, [])

    if not config_names:
        raise ConfigError(
            f"No '{family}' configs listed in {label_config_path}\n"
            f"Add config names under the '{family}:' key."
        )

    config_root = case_dir.parent / "config"
    configs = []
    for name in config_names:
        preset_path = _find_preset(config_root, name)
        if preset_path is None:
            raise ConfigError(
                f"Preset not found: {name}.yaml in {config_root}/*/\n"
                f"Referenced in {label_config_path} under '{family}'."
            )
        preset = yaml.safe_load(preset_path.read_text())
        _enrich_config(preset, preset_path)
        configs.append(preset)

    return configs


def resolve_linear_params(
    cfg: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, Any]:
    """为单个训练 fold 解析线性模型 preset 的构造参数。

    多数 preset 直接给出绝对 ``alpha``，此时原样返回。Lasso 与 ElasticNet 等 L1
    preset 也可以指定 ``alpha_frac``，即数据驱动退化边界 ``alpha_max`` 的比例；
    ``alpha_max`` 是使全部系数收缩为零的最小 alpha。由于 ``alpha_max`` 根据每个
    fold 的标准化设计矩阵计算，``alpha_frac`` 能针对不同案例和 fold 自动校准
    正则网格，使小于 1 的比例至少保留一个非零系数。这样可避免低信号案例使用固定
    alpha 时落在 ``alpha_max`` 之上，导致整个 L1 模型族静默退化并被丢弃。

    Lasso 的退化边界为 ``max|X^T(y - y_bar)| / n``；ElasticNet 还需除以
    ``l1_ratio``，因为只有 L1 项决定变量能否进入模型。

    参数
    ----------
    cfg : dict
        含 ``params`` 字典的 preset 配置，例如 :func:`load_configs` 的结果。
    X_train, y_train : np.ndarray
        当前 fold 的标准化训练设计矩阵与目标值。

    返回
    -------
    dict
        已解析 ``alpha`` 并移除 ``alpha_frac`` 的构造参数。
    """
    params = dict(cfg["params"])
    frac = params.pop("alpha_frac", None)
    if frac is None:
        return params

    n = X_train.shape[0]
    residual = y_train - y_train.mean()
    alpha_max = float(np.max(np.abs(X_train.T @ residual))) / n
    l1_ratio = params.get("l1_ratio", 1.0)
    params["alpha"] = frac * alpha_max / l1_ratio
    return params


# ---------------------------------------------------------------------------
# CV fold 预处理
# ---------------------------------------------------------------------------


def _replace_temporal_columns(
    dataset_pd: pd.DataFrame,
    mask: np.ndarray,
    temporal_by_fold: pd.DataFrame,
    temporal_keys: list[str],
    temporal_feature_names: list[str],
    fold_id: int,
) -> pd.DataFrame:
    """用 fold 专属取值替换数据切片中的时序特征字段。

    返回掩码选中记录的副本，其中时序字段已被覆盖。
    """
    rows = dataset_pd.loc[mask].copy()
    fold_temp = temporal_by_fold[temporal_by_fold["fold"] == fold_id].drop(columns=["fold"])
    fold_temp = fold_temp.drop_duplicates(subset=temporal_keys, keep="last")

    # 删除旧时序字段，再合并当前 fold 对应的时序特征
    rows = rows.drop(columns=temporal_feature_names, errors="ignore")
    rows = rows.merge(fold_temp, on=temporal_keys, how="left")
    return rows


def prepare_cv_folds(
    dataset_pd: pd.DataFrame,
    splits: list[dict[str, Any]],
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str | None,
    temporal_by_fold: pd.DataFrame | None = None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    train_sample_frac: float = 1.0,
    eval_label_col: str | None = None,
) -> list[dict[str, Any]]:
    """通过缺失值插补与标准化，将数据预处理为 train/validation folds。

    对每个 CV split 按日期区间筛选数据，删除标签为 NaN 的记录，以中位数插补
    缺失特征并执行标准化，最终返回可直接用于模型拟合的 fold 字典列表。

    参数
    ----------
    dataset_pd : pd.DataFrame
        包含特征、标签、日期和 entity 字段的完整 pandas DataFrame。
    splits : list[dict]
        walk-forward splits，包含 fold、train_start、train_end、val_start、val_end。
    feature_names : list[str]
        特征字段名。
    label_col : str
        目标字段名。
    date_col : str
        日期或 timestamp 字段名。
    entity_col : str or None
        用于横截面 IC 的 entity 字段；单一 entity 数据传入 None。
    temporal_by_fold : pd.DataFrame, optional
        含 ``fold`` 字段的逐 fold 时序特征。提供后，各 fold 的时序特征会替换为
        只在该 fold 训练数据上拟合的专属取值，避免前视偏差。
    temporal_keys : list[str], optional
        时序特征 join key，例如 ``['timestamp', 'symbol']``。
    temporal_feature_names : list[str], optional
        需要逐 fold 替换的时序特征字段名。

    返回
    -------
    list[dict]
        字典列表，每项包含 fold、X_train、X_val、y_train、y_val、meta
        （validation 元数据 DataFrame）、dates、entities、n_train、n_val。
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    dates_series = dataset_pd[date_col]
    folds = []

    for split in splits:
        fold_id = split["fold"]
        val_start = split.get("val_start", split.get("test_start"))
        val_end = split.get("val_end", split.get("test_end"))

        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_mask = (dates_series >= val_start) & (dates_series <= val_end)

        if has_fold_temporal:
            train_rows = _replace_temporal_columns(
                dataset_pd,
                train_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            val_rows = _replace_temporal_columns(
                dataset_pd,
                val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            X_train = train_rows[feature_names].values
            y_train = train_rows[label_col].values
            X_val = val_rows[feature_names].values
            y_val = val_rows[label_col].values
            y_eval = val_rows[eval_label_col].values if eval_label_col else None
            del train_rows, val_rows
        else:
            X_train = dataset_pd.loc[train_mask, feature_names].values
            y_train = dataset_pd.loc[train_mask, label_col].values
            X_val = dataset_pd.loc[val_mask, feature_names].values
            y_val = dataset_pd.loc[val_mask, label_col].values
            y_eval = dataset_pd.loc[val_mask, eval_label_col].values if eval_label_col else None

        if len(X_train) == 0 or len(X_val) == 0:
            print(f"  Fold {fold_id}: SKIP (empty train={len(X_train)}, val={len(X_val)})")
            continue

        # 删除标签为 NaN 的记录
        train_valid = ~np.isnan(y_train)
        val_valid = ~np.isnan(y_val)
        X_train, y_train = X_train[train_valid], y_train[train_valid]
        X_val, y_val = X_val[val_valid], y_val[val_valid]
        if y_eval is not None:
            y_eval = y_eval[val_valid]

        # 按需对训练集抽样；validation 不抽样，OOS IC 使用完整 validation 切片。
        # walk-forward CV 结构保持不变，只降低 fold 内训练记录密度；随机种子与
        # fold_id 绑定，以保证可复现。
        if 0.0 < train_sample_frac < 1.0 and len(X_train) > 0:
            n_keep = max(1, int(len(X_train) * train_sample_frac))
            rng = np.random.default_rng(RANDOM_SEED + fold_id)
            keep_idx = rng.choice(len(X_train), size=n_keep, replace=False)
            keep_idx.sort()
            X_train = X_train[keep_idx]
            y_train = y_train[keep_idx]

        # 预处理：中位数插补与标准化
        preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        X_train_s = preprocessor.fit_transform(X_train)
        X_val_s = preprocessor.transform(X_val)
        X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
        X_val_s = np.nan_to_num(X_val_s, nan=0.0, posinf=0.0, neginf=0.0)

        val_meta = dataset_pd.loc[val_mask].iloc[val_valid.nonzero()[0]]

        folds.append(
            {
                "fold": fold_id,
                "X_train": X_train_s,
                "X_val": X_val_s,
                "y_train": y_train,
                "y_val": y_val,
                "y_eval": y_eval,
                "meta": val_meta,
                "dates": val_meta[date_col].values,
                "entities": val_meta[entity_col].values if entity_col else None,
                "n_train": len(X_train),
                "n_val": len(X_val),
            }
        )

    return folds


def prepare_single_fold(
    dataset: pl.DataFrame | pd.DataFrame,
    split: dict[str, Any],
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str | None,
    temporal_by_fold: pd.DataFrame | None = None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    *,
    train_sample_frac: float = 1.0,
    eval_label_col: str | None = None,
) -> dict[str, Any] | None:
    """预处理单个 CV fold：插补、标准化并返回数组。

    处理逻辑与 ``prepare_cv_folds`` 相同，但每次只处理一个 split。对于一次性展开
    全部 folds 会超过可用内存的大型数据集，应使用该函数。

    输入可以是 Polars 或 pandas DataFrame。使用 Polars 时，只将当前 fold 的记录
    转换为 NumPy，从而避免复制整份 pandas 数据；以 us_equities_panel 为例，
    完整副本约占 5 GB。

    参数
    ----------
    train_sample_frac : float, optional
        保留的训练记录比例，1.0 表示全部。语义与 ``prepare_cv_folds`` 和
        ``prepare_gbm_folds`` 相同：validation 永不抽样，随机种子与 fold_id
        绑定以保证可复现。

    若 fold 为空，即没有 train 或 validation 记录，则返回 None。
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fold_id = split["fold"]
    val_start = split.get("val_start", split.get("test_start"))
    val_end = split.get("val_end", split.get("test_end"))

    _has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    if isinstance(dataset, pl.DataFrame):
        # Polars 路径：直接切片并转换为 NumPy，不经过 pandas。先将字符串 split
        # 边界转换为日期字段对应的时间类型。
        col_dtype = dataset.schema[date_col]
        _cast = pl.lit  # 默认直接传递
        if col_dtype == pl.Date:
            import datetime

            def _cast(s):
                return pl.lit(datetime.date.fromisoformat(str(s)[:10]))
        elif col_dtype in (pl.Datetime, pl.Datetime("us"), pl.Datetime("ns"), pl.Datetime("ms")):
            import datetime

            def _cast(s, _dt=col_dtype):
                # 转换为字段的精确类型，保留时间分辨率与时区，例如 crypto 的
                # timestamp 为 Datetime('ms', 'UTC')。
                try:
                    d = datetime.datetime.fromisoformat(str(s))
                except ValueError:
                    d = datetime.datetime.fromisoformat(f"{str(s)[:10]}T00:00:00")
                return pl.lit(d).cast(_dt)

        train_df = dataset.filter(
            (pl.col(date_col) >= _cast(split["train_start"]))
            & (pl.col(date_col) <= _cast(split["train_end"]))
        )
        val_df = dataset.filter(
            (pl.col(date_col) >= _cast(val_start)) & (pl.col(date_col) <= _cast(val_end))
        )

        if len(train_df) == 0 or len(val_df) == 0:
            print(f"  Fold {fold_id}: SKIP (empty train={len(train_df)}, val={len(val_df)})")
            return None

        # 若有逐 fold 时序特征，则替换相应字段
        if _has_fold_temporal:
            fold_temp_pd = temporal_by_fold[temporal_by_fold["fold"] == fold_id].drop(
                columns=["fold"]
            )
            fold_temp_pl = pl.from_pandas(fold_temp_pd)
            fold_temp_pl = fold_temp_pl.unique(subset=temporal_keys, keep="last")
            # 将时序 join key 转换为与数据集一致的类型
            for k in temporal_keys:
                if k in fold_temp_pl.columns and fold_temp_pl.schema[k] != train_df.schema[k]:
                    fold_temp_pl = fold_temp_pl.cast({k: train_df.schema[k]})

            for df_name in ("train_df", "val_df"):
                df = train_df if df_name == "train_df" else val_df
                df = df.drop(temporal_feature_names)
                df = df.join(fold_temp_pl, on=temporal_keys, how="left")
                if df_name == "train_df":
                    train_df = df
                else:
                    val_df = df

        # 删除标签为空的记录
        train_df = train_df.filter(pl.col(label_col).is_not_null() & pl.col(label_col).is_not_nan())
        val_df = val_df.filter(pl.col(label_col).is_not_null() & pl.col(label_col).is_not_nan())

        X_train = train_df.select(feature_names).to_numpy()
        y_train = train_df[label_col].to_numpy()
        X_val = val_df.select(feature_names).to_numpy()
        y_val = val_df[label_col].to_numpy()
        y_eval = val_df[eval_label_col].to_numpy() if eval_label_col else None

        # validation 元数据保留 ID 字段，供 IC 计算与预测结果组装使用
        id_cols = [c for c in dataset.columns if c in ID_COLS]
        val_meta_pl = val_df.select(id_cols)
        dates = val_df[date_col].to_numpy()
        entities = val_df[entity_col].to_numpy() if entity_col else None

        del train_df, val_df
    else:
        # pandas 路径，供 prepare_cv_folds 的调用方使用
        dates_series = dataset[date_col]
        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_mask = (dates_series >= val_start) & (dates_series <= val_end)

        if _has_fold_temporal:
            train_rows = _replace_temporal_columns(
                dataset,
                train_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            val_rows = _replace_temporal_columns(
                dataset,
                val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            X_train = train_rows[feature_names].values
            y_train = train_rows[label_col].values
            X_val = val_rows[feature_names].values
            y_val = val_rows[label_col].values
            y_eval = val_rows[eval_label_col].values if eval_label_col else None
        else:
            X_train = dataset.loc[train_mask, feature_names].values
            y_train = dataset.loc[train_mask, label_col].values
            X_val = dataset.loc[val_mask, feature_names].values
            y_val = dataset.loc[val_mask, label_col].values
            y_eval = dataset.loc[val_mask, eval_label_col].values if eval_label_col else None

        if len(X_train) == 0 or len(X_val) == 0:
            print(f"  Fold {fold_id}: SKIP (empty train={len(X_train)}, val={len(X_val)})")
            return None

        train_valid = ~np.isnan(y_train)
        val_valid = ~np.isnan(y_val)
        X_train, y_train = X_train[train_valid], y_train[train_valid]
        X_val, y_val = X_val[val_valid], y_val[val_valid]
        if y_eval is not None:
            y_eval = y_eval[val_valid]

        if _has_fold_temporal:
            val_meta_pd = val_rows.iloc[val_valid.nonzero()[0]]
        else:
            val_meta_pd = dataset.loc[val_mask].iloc[val_valid.nonzero()[0]]
        dates = val_meta_pd[date_col].values
        entities = val_meta_pd[entity_col].values if entity_col else None
        val_meta_pl = None  # 下方使用 val_meta_pd

    # 按需对训练集抽样；validation 不抽样，OOS IC 使用完整 validation 切片。
    # 随机种子与 fold_id 绑定，以保证可复现。
    if 0.0 < train_sample_frac < 1.0 and len(X_train) > 0:
        n_keep = max(1, int(len(X_train) * train_sample_frac))
        rng = np.random.default_rng(RANDOM_SEED + fold_id)
        keep_idx = rng.choice(len(X_train), size=n_keep, replace=False)
        keep_idx.sort()
        X_train = X_train[keep_idx]
        y_train = y_train[keep_idx]

    # 预处理：中位数插补与标准化
    preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train_s = preprocessor.fit_transform(X_train)
    X_val_s = preprocessor.transform(X_val)
    X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_val_s = np.nan_to_num(X_val_s, nan=0.0, posinf=0.0, neginf=0.0)

    n_train, n_val = len(X_train), len(X_val)
    del X_train, X_val  # 释放未标准化数组

    return {
        "fold": fold_id,
        "X_train": X_train_s,
        "X_val": X_val_s,
        "y_train": y_train,
        "y_val": y_val,
        "y_eval": y_eval,
        "meta_pl": val_meta_pl,  # 输入为 Polars 时返回 Polars DataFrame
        "meta": val_meta_pd if val_meta_pl is None else None,  # 输入为 pandas 时返回
        "dates": dates,
        "entities": entities,
        "n_train": n_train,
        "n_val": n_val,
    }


# ---------------------------------------------------------------------------
# IC 计算
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 分类指标
# ---------------------------------------------------------------------------


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_values: list,
) -> dict[str, float]:
    """根据预测结果计算分类指标。

    同时支持二元标签和有序多类别标签。本项目以类别概率的期望值
    ``proba @ class_values`` 保存分类预测，即 ``y_score``：

    - 二元标签 {0, 1}：y_score 即 p(class=1)；
    - 取其他值的二元标签：y_score 由类别概率线性变换得到；
    - 有序多类别标签：y_score 是加权排序分数。

    参数
    ----------
    y_true : np.ndarray
        真实类别标签，整数取值与 ``class_values`` 一致。
    y_score : np.ndarray
        预测分数，即类别概率的期望值。
    class_values : list
        已排序的唯一类别值，例如 ``[0, 1]`` 或 ``[-1, 0, 1]``。

    返回
    -------
    dict[str, float]
        指标名到数值的字典；键集合取决于二元或多类别任务。
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        brier_score_loss,
        log_loss,
        roc_auc_score,
    )

    valid = np.isfinite(y_score) & np.isfinite(y_true)
    if valid.sum() < 10:
        return {}

    yt = y_true[valid]
    ys = y_score[valid]
    cv = sorted(class_values)
    n_classes = len(cv)

    metrics: dict[str, float] = {}

    if n_classes == 2:
        # 二元分类：将期望值还原为 p(positive_class)
        c0, c1 = cv[0], cv[1]
        # expected_value = p * c1 + (1 - p) * c0，因此 p = (ev - c0) / (c1 - c0)
        span = c1 - c0
        if span > 0:
            p1 = (ys - c0) / span
        else:
            return {}

        p1 = np.clip(p1, 1e-15, 1 - 1e-15)
        y_binary = (yt == c1).astype(int)
        y_pred_class = (p1 >= 0.5).astype(int)

        metrics["auc_roc"] = float(roc_auc_score(y_binary, p1))
        metrics["log_loss"] = float(log_loss(y_binary, p1))
        metrics["brier_score"] = float(brier_score_loss(y_binary, p1))
        metrics["accuracy"] = float(accuracy_score(y_binary, y_pred_class))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_binary, y_pred_class))

        # AUC-PR（average precision）单独导入，因为该导入可能失败
        try:
            from sklearn.metrics import average_precision_score

            metrics["auc_pr"] = float(average_precision_score(y_binary, p1))
        except Exception as exc:
            warnings.warn(f"AUC-PR computation failed: {exc}", stacklevel=2)

    else:
        # 有序多类别：分配到最近的类别值
        y_pred_class_vals = np.array([cv[np.argmin(np.abs(np.array(cv) - s))] for s in ys])
        y_pred_class = y_pred_class_vals
        metrics["accuracy"] = float(accuracy_score(yt, y_pred_class))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(yt, y_pred_class))

        # 针对各二元切分使用排序分数计算 AUC。对有序 {-1,0,1} 标签，将期望值视为
        # 排序分数，并按 one-vs-rest 方式计算 AUC。
        for c in cv:
            y_bin = (yt == c).astype(int)
            if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                # 分数越高，属于更高类别的可能性越大
                score = ys if c == max(cv) else -ys if c == min(cv) else np.abs(ys)
                auc = float(roc_auc_score(y_bin, score))
                metrics[f"auc_class_{c}"] = auc

    return metrics
