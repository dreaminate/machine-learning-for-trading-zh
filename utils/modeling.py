"""第 11 章及后续 Notebook 共用的建模基础设施。

主要接口：
- ``load_modeling_dataset()``：加载并连接金融特征、时序特征与标签，识别数据结构；
- ``load_configs()``：根据标签 YAML 与预设 加载模型配置；
- ``prepare_cv_folds()``：将数据预处理为训练/验证各折，包括插补和标准化；
- ``ModelingDataset``：保存连接后数据及已识别数据结构 的容器。

横截面 IC 本身由库计算：直接对包含 (date, symbol, y_true, y_pred) 的 Polars 数据框调用
``ml4t.diagnostic.metrics.cross_sectional_ic``。下方的 ``cross_sectional_ic_mean()``
为持有对齐 NumPy 数组的调用方提供适配；scikit-learn 或 Optuna 目标函数在折内拿到的就是这种数据。

用法：
    from utils.modeling import load_modeling_dataset, load_configs, prepare_cv_folds

    mds = load_modeling_dataset("etfs", "fwd_ret_21d")
    configs = load_configs("etfs", "fwd_ret_21d", family="linear")
    folds = prepare_cv_folds(mds.dataset.to_pandas(), mds.splits, ...)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.artifact_specs import (
    load_feature_spec,
    load_label_spec,
    resolve_label_buffer,
    resolve_label_buffer_unit,
    resolve_label_horizon,
    resolve_market_semantics,
    resolve_storage_path,
)
from utils.cv_splits import generate_cv_splits, make_wf_config

RANDOM_SEED = 42
MIN_TEMPORAL_DATE_COVERAGE = 0.95  # 允许日历边缘的短缺口，不允许缺失整个窗口。
# 时序模型在预热期无法输出数值，只在训练窗口开头允许这类缺口。
# 对 crypto_perps_funding 实测，其 GARCH 和 HMM 特征采用 90 根 K 线的滚动 z-score：
# 第 0 折为 97/2024 个日期（4.8%），第 1 折为 119/1935（6.1%）。
# 折 ID 已错位的过时产物会呈现约占窗口一半的开头缺口，因此此上限仍会拒绝它。
MAX_TEMPORAL_WARMUP_FRACTION = 0.10


def file_sha256(path: Path) -> str:
    """输入产物的 SHA-256 摘要，用于将输入纳入缓存键。"""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_sha256(array: np.ndarray) -> str:
    """对数组形状、数据类型和连续存储的数值计算哈希。

    覆盖文件摘要无法反映的内容：读取源文件后进行的筛选、标的数量限制、
    行顺序、特征顺序及清理规则。
    """
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(repr(contiguous.shape).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def canonical_sha256(payload: Mapping) -> str:
    """以稳定的键顺序和日期序列化方式，对嵌套约定计算哈希。"""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def notebook_cache_signature(
    notebook_py: Path,
    *,
    inputs: Mapping[str, str],
    settings: Mapping[str, object],
) -> dict:
    """Notebook 与缓存拟合结果一同保存的签名，用于发现过时结果。

    仅以文件是否存在来判断缓存，是正确性隐患，而非便利：
    修改生成结果的代码后，Notebook 会在新源码下无提示地重新发布上次运行的数值。
    发布页面便声称这些结果由自身代码计算而来，溯源记录也捕捉不到这一问题，
    因为它绑定的是 .py 与 .ipynb，而两者都是新的。

    因此，签名除输入摘要和影响拟合的设置外，还包含 Notebook 自身的源码摘要。
    对 Notebook 的任何编辑都会使缓存失效；这有意比跟踪关键函数更粗：
    不必要的重跑只消耗时间，漏掉一次必要重跑却会让书中出现错误数值。
    """
    return {
        "notebook_source_sha256": file_sha256(notebook_py),
        "inputs": dict(inputs),
        "settings": dict(settings),
    }


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    """根据校准分数，计算覆盖率为 ``coverage`` 的拆分共形区间半宽。

    拆分共形预测通过取第 ``ceil((n + 1) * coverage)`` 小的校准分数，
    获得有限样本覆盖保证；这里必须真正向上取整。
    该值必须是校准集中确实存在、且位于该名次的分数。

    ``np.quantile`` 的两种直观写法都无法表达这一点。
    默认方法在相邻两个分数之间插值，得到的区间比该名次对应的区间更窄，
    缺少的恰好是向上取整要提供的有限样本余量。
    ``method="higher"`` 虽向上取到真实分数，但仍把分位水平映射到
    ``n - 1`` 个间隔，而非 ``n`` 个名次。
    因此对所有 ``k < n``，传入 ``k / n`` 会选中名次 ``k + 1``：
    实测 n=100、k=91 时选中第 92 名；n=1000、k=901 时选中第 902 名。
    这使区间偏宽而非偏窄，不破坏覆盖保证，
    但它不是该方法定义的区间，也不是周围文字所声称的区间。

    当 ``k > n`` 时，没有校准分数能达到请求的覆盖率；
    五个校准样本无法保证 90% 覆盖，此时区间无界。
    ``method="higher"`` 却无提示地返回最大分数，声称了数据无法支持的保证。

    这种情况下返回 ``inf``，使生成的区间无界，而且明确体现这一点。

    无穷分数保留并参与排序，不会被过滤：它是真实的不一致性分数，
    排在所有有限值之上。删除它会缩小 ``n``，
    返回比校准集所支持的范围*更窄*的区间。
    NaN 分数则完全没有名次，因此应拒绝而非删除；
    原因相同：无提示地删除它，会改变计算覆盖保证时的分母。
    """
    if not 0 < coverage < 1:
        raise ValueError(f"coverage must lie strictly between 0 and 1, got {coverage}")
    ranked = np.asarray(scores, dtype=float)
    n_nan = int(np.isnan(ranked).sum())
    if n_nan:
        raise ValueError(
            f"{n_nan} of {ranked.size} calibration scores are NaN and cannot be ranked. "
            "A conformal quantile is a rank in the calibration set, so dropping them would "
            "change the sample size the coverage guarantee is computed from."
        )
    n = ranked.size
    if n == 0:
        return float("inf")
    rank = math.ceil((n + 1) * coverage)
    if rank > n:
        return float("inf")
    return float(np.partition(ranked, rank - 1)[rank - 1])


def seed_everything(seed: int = RANDOM_SEED) -> None:
    """设置全部随机种子，保证 CPU 与 GPU 计算可复现。

    必须在任何随机操作之前调用。若要求逐折可复现，应在每折开始时再次调用：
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
    """保存完整连接后的建模数据及已识别数据结构。"""

    dataset: pl.DataFrame
    feature_names: list[str]
    label_col: str
    date_col: str
    entity_cols: list[str]
    join_cols: list[str]
    splits: list[dict[str, Any]]
    label_buffer: str
    # 数据加载自哪个案例。持久化或缓存由该数据集派生的任何结果时，调用方都需要它，
    # 否则无法从数据框中恢复案例身份。
    case_study_id: str = ""
    cv_config: Any = None  # WalkForwardConfig，可选，避免强制导入依赖
    task_type: str = "regression"  # "regression" 或 "classification"
    num_classes: int = 0  # 回归为 0，分类为 2 或更大
    class_values: list = field(default_factory=list)  # 分类任务中已排序的不同类别值
    # 带 'fold' 列的逐折时序特征，加载函数尽可能延迟读取。
    # us_equities_panel 的该产物有 6,870 万行，完整物化曾使整次运行占用 8.7 GB，
    # 而各调用方都只需要一折。必须通过 ``fold_temporal_frame`` 访问，绝不直接按下标读取。
    temporal_by_fold: pl.LazyFrame | pl.DataFrame | pd.DataFrame | None = None
    temporal_keys: list[str] = field(default_factory=list)  # 时序特征的连接键
    temporal_feature_names: list[str] = field(default_factory=list)  # 时序特征列名
    temporal_artifact_splits: list[dict[str, Any]] = field(default_factory=list)
    # 构建设计矩阵所用的浮点类型，读取自案例的 ``features.storage_dtype``；
    # 各折预处理遵守这一声明，不固定为 float64。
    feature_dtype: str = "float64"
    # 分类预测评分所依据的连续收益标签。回归标签对应 None。
    # 设置后，该列位于 ``dataset`` 中，下游 IC 计算必须使用它，而非二元 ``label_col``。
    eval_label_col: str | None = None
    # 面板自带的特征列表，不受加载请求中 ``columns`` 投影影响。
    # ``feature_names`` 描述 ``dataset`` 中的数据框，随投影缩减；此列表描述产物本身，不随之缩减。
    # 登记的身份标识必须读取此列表，避免调用方缩减自己的加载范围时，
    # 重新生成从未改动的运行的键。未作投影时，它与 ``feature_names`` 相同。
    # 只有手动构建、而非由 ``load_modeling_dataset`` 构建的 ``ModelingDataset`` 才会为空；
    # 此时 ``input_lineage`` 回退到 ``feature_names``，行为与原来完全一致。
    panel_feature_names: list[str] = field(default_factory=list)
    # 推导 ``input_lineage`` 所需的输入：产物路径与标的池缩减信息，
    # 否则无法从此对象恢复这些信息。
    lineage_inputs: dict[str, Any] = field(default_factory=dict, repr=False)
    _input_lineage: dict[str, Any] | None = field(default=None, init=False, repr=False)

    @property
    def input_lineage(self) -> dict[str, Any]:
        """定义身份标识的输入沿袭信息，在首次使用时计算。

        持久化结果的训练规格包含这份载荷，防止已变化的产物或交叉验证窗口复用旧训练哈希。
        它为每份输入产物计算摘要，这些产物可达 GB 级：
        仅 nasdaq100 的特征 parquet 就有 7 GB，计算哈希约需 12 秒。
        但只有将其传给 ``build_training_spec`` 的 Notebook 才需要它。
        在这里计算，而不在 ``load_modeling_dataset`` 中计算，
        可让其他所有调用方免于承担这项开销。
        """
        if self._input_lineage is None:
            if not self.lineage_inputs:
                raise ValueError(
                    "input_lineage is unavailable: this ModelingDataset was built without "
                    "lineage_inputs. Construct it via load_modeling_dataset()."
                )
            self._input_lineage = build_modeling_input_lineage(
                artifacts=self.lineage_inputs["artifacts"],
                feature_names=self.panel_feature_names or self.feature_names,
                splits=self.splits,
                label_buffer=self.label_buffer,
                task_type=self.task_type,
                eval_label_col=self.eval_label_col,
                max_symbols=self.lineage_inputs["max_symbols"],
                symbols=self.lineage_inputs["symbols"],
                feature_dtype=self.feature_dtype,
            )
        return self._input_lineage


def _sha256_file(path: Path) -> str:
    """对定义身份标识的输入产物字节计算摘要。

    相同编码下重复写入的摘要稳定，不同编码则不保证相同。
    两份保存相同数据的 parquet 若采用不同压缩编解码器或行组大小，哈希就不同。
    此摘要位于 `computation.feature_artifacts` 和 `computation.input_data_spec.artifacts` 中，
    两者又位于参与哈希的 `computation` 区块内，
    因此改变编码会为每个读取该产物的运行生成不同的 `training_hash`。

    两项措施限制这种变化。`artifact_digest._PARQUET_WRITE_SETTINGS`
    明确声明产物的写入编码，不继承库默认值；
    `tests/test_artifact_digest_encoding.py` 记录固定数据框在该设置下生成的字节。
    因此变化会先表现为测试失败，而不是让注册表为同一次工作产生两个身份。

    `artifact_digest.value_digest` 对列*值*计算摘要，是新身份版本应在此采用的方法；
    但现在改用它，会重新生成九个在用注册表中全部 1,305 次训练运行的键，
    这属于重新推导，而非修复。
    """
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_modeling_input_lineage(
    *,
    artifacts: dict[str, Path],
    feature_names: list[str],
    splits: list[dict[str, Any]],
    label_buffer: str,
    task_type: str,
    eval_label_col: str | None,
    max_symbols: int,
    symbols: list[str] | None,
    feature_dtype: str = "float64",
) -> dict[str, Any]:
    """构建持久化训练运行所携带的可移植输入身份标识。

    ``feature_dtype`` 参与身份标识，因为精度声明不会反映在产物文件中。
    案例读取的 parquet 不随精度声明变化；若不记录该项，
    双精度与单精度拟合结果就会解析为相同训练身份，
    注册表会向请求另一种精度的规格返回旧结果。

    只有该值不是 ``float64`` 时才写入载荷。
    无条件添加一个键会改变每个案例的指纹，包括未作任何声明的另外八个案例，
    并使它们所有已登记训练运行失效。
    省略默认值可使既有指纹逐字保持原样，只为作出声明的案例生成新指纹。
    今后的任何默认项也必须以相同方式添加，原因相同。
    """
    split_fields = ("fold", "train_start", "train_end", "val_start", "val_end")

    def _normalize(key: str, value: Any) -> str:
        # 对 pd.Timestamp 使用 str() 会根据调用方边界是否含时区，生成
        # "2019-01-07 00:00:00" 或 "...+00:00"，使同一窗口因读取方式不同而产生不同指纹。
        if key == "fold":
            return str(value)
        return pd.Timestamp(value).tz_localize(None).isoformat()

    normalized_splits = [
        {key: _normalize(key, split[key]) for key in split_fields if split.get(key) is not None}
        for split in splits
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "artifacts": {
            name: {"sha256": _sha256_file(path), "size": path.stat().st_size}
            for name, path in sorted(artifacts.items())
        },
        "feature_names": list(feature_names),
        "splits": normalized_splits,
        "label_buffer": label_buffer,
        "task_type": task_type,
        "eval_label_col": eval_label_col,
        "max_symbols": int(max_symbols),
        "symbols": sorted(symbols) if symbols else None,
    }
    if feature_dtype != "float64":
        payload["feature_dtype"] = feature_dtype
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["fingerprint"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


# ---------------------------------------------------------------------------
# CV 与评估协议配置
# ---------------------------------------------------------------------------


@dataclass
class WalkForwardConfig:
    """滚动前推交叉验证配置。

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


# `labels.buffer` 指定一个时长，其单位决定由哪个防护字段承载。
# 保留这些别名，不交给 pandas 规范化：`8H` 和 `15T` 都是已弃用写法，
# pandas 2.3 仍接受但会发出 FutureWarning，pandas 3 则移除支持，
# 而 `crypto_perps_funding` 声明的正是 `8H`。
_BUFFER_UNITS = {
    "d": "days",
    "day": "days",
    "days": "days",
    "h": "hours",
    "hour": "hours",
    "hours": "hours",
    "t": "minutes",
    "m": "minutes",
    "min": "minutes",
    "mins": "minutes",
    "minute": "minutes",
    "minutes": "minutes",
    "w": "weeks",
    "week": "weeks",
    "weeks": "weeks",
}
# 一个月并非固定时长。划分器接受 Timedelta，因此声明的一个月按 30 天处理；
# `us_firm_characteristics` 声明 `1M`，一直使用这一数值。
# `M` 区分大小写，且在上方映射表之前匹配，因为小写 `m` 表示分钟。
_CALENDAR_MONTH_DAYS = 30
_BUFFER_RE = re.compile(r"^(\d+)\s*([A-Za-z]+)$")
_BUFFER_ACCEPTED = (
    "a whole number and a unit (`21D`, `8H`, `16min`, `5W`, `1M` for a 30-day "
    "month), or an ISO 8601 duration (`P21D`, `PT16M`)"
)


def _label_horizon_guards(buffer: str) -> dict[str, int]:
    """将 ``labels.buffer`` 字符串转换为防止泄露的字段。

    无法解析的内容一律抛出 ``ValueError``，绝不能继续返回空字典：
    ``_label_horizon_to_iso`` 曾将空字典转为 ``"P0D"``，
    使本函数不认识的缓冲变成*完全没有隔离期*，既不抛出异常，也不记录日志。
    ``nasdaq100_microstructure`` 曾处于这种状态，
    因为 ``16min`` 不匹配任何单字符分支。
    """
    text = str(buffer).strip()
    if not text:
        msg = f"labels.buffer is empty; expected {_BUFFER_ACCEPTED}"
        raise ValueError(msg)

    match = _BUFFER_RE.match(text)
    if match and match.group(2) == "M":
        return {"label_horizon_days": int(match.group(1)) * _CALENDAR_MONTH_DAYS}
    if match and match.group(2).lower() in _BUFFER_UNITS:
        value, unit = int(match.group(1)), _BUFFER_UNITS[match.group(2).lower()]
        if unit == "weeks":
            return {"label_horizon_days": value * 7}
        return {f"label_horizon_{unit}": value}

    # 其他写法，例如 ISO 8601 时长或 `2h30min` 这样的组合，交给 pandas 处理，
    # 与划分器自身配置的做法一致。
    try:
        delta = pd.Timedelta(text)
    except ValueError as exc:
        msg = f"Cannot read labels.buffer {text!r}; expected {_BUFFER_ACCEPTED}"
        raise ValueError(msg) from exc
    if delta < pd.Timedelta(0):
        msg = f"labels.buffer {text!r} is negative; an embargo cannot run backwards"
        raise ValueError(msg)
    total = delta.total_seconds()
    if total != int(total):
        # int() 会截断，亚秒级缓冲会变成 0 秒，通过下方的整日检查并被读为 `P0D`，
        # 于是从另一条路径产生本函数本应阻止的、无提示的零隔离期。
        msg = (
            f"labels.buffer {text!r} is {delta}, which carries a fraction of a second; "
            f"the leakage guards carry whole days, hours or minutes"
        )
        raise ValueError(msg)
    seconds = int(total)
    if seconds % 86400 == 0:
        return {"label_horizon_days": seconds // 86400}
    if seconds % 3600 == 0:
        return {"label_horizon_hours": seconds // 3600}
    if seconds % 60 == 0:
        return {"label_horizon_minutes": seconds // 60}
    msg = (
        f"labels.buffer {text!r} is {delta}, which is not a whole number of "
        f"minutes; the leakage guards carry days, hours or minutes"
    )
    raise ValueError(msg)


def _buffer_guards(buffer: str, setup_path: Path) -> dict[str, int]:
    """``_label_horizon_guards`` 的封装，在错误信息中加入声明该值的文件。

    用户读到 `Cannot read labels.buffer '5 weeks'` 时，
    需要知道九份设置中哪一份声明了该值；仅靠解析器无法获知。
    """
    try:
        return _label_horizon_guards(buffer)
    except ValueError as exc:
        msg = f"{exc} (declared in {setup_path})"
        raise ValueError(msg) from exc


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
        # "21D"、"8h"、"15T"、"60m"、"16min"、"1M"，见 _label_horizon_guards。
        "leakage_guards": _buffer_guards(labels.get("buffer", "21D"), path),
    }

    return protocol


def _label_horizon_to_iso(leakage_guards: dict) -> str:
    """将标签期限转换为 ISO 8601 时长字符串。

    防泄露配置没有期限时抛出异常。此前返回的 ``"P0D"`` 是合法的零隔离期，
    因此无法解析的缓冲与刻意声明的无隔离期会产生相同配置，两者无法区分。
    若要不设隔离期，应显式声明 ``0D``。
    """
    if "label_horizon_days" in leakage_guards:
        return f"P{leakage_guards['label_horizon_days']}D"
    if "label_horizon_hours" in leakage_guards:
        return f"PT{leakage_guards['label_horizon_hours']}H"
    if "label_horizon_minutes" in leakage_guards:
        return f"PT{leakage_guards['label_horizon_minutes']}M"
    msg = (
        f"Leakage guards {leakage_guards!r} carry no label horizon, so there is no "
        f"embargo to apply. Declare `labels.buffer: 0D` for no embargo."
    )
    raise ValueError(msg)


def get_cv_config(case_study_id: str) -> WalkForwardConfig:
    """从案例 ``setup.yaml`` 加载滚动前推交叉验证配置。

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
    ``Spearman(score, binary_label)``，结果会退化为 ``2·(AUC − 0.5)``。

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


def get_direction_labels(case_study_id: str, label: str) -> tuple[str, ...]:
    """返回由给定连续收益标签划分得到的分类标签。

    反向读取 ``labels.classification_eval_label``。
    它声明每个分类标签派生自哪个连续收益；反转后便可得知某项收益有哪些方向标签，
    这正是用 AUC 评估回归模型所需的信息。
    不为反向映射增加独立声明，同一份映射不会与自身矛盾。

    案例未为该收益声明分类标签时返回空元组；九个案例中有五个如此。
    """
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    mapping = (setup.get("labels") or {}).get("classification_eval_label") or {}
    return tuple(sorted(k for k, v in mapping.items() if v == label))


def verify_artifact_sidecars(
    artifacts: Mapping[str, Path],
    *,
    require_sidecar: bool = True,
    values: bool = True,
) -> dict[str, str]:
    """逐项对照生成方写入的配套摘要文件，校验输入产物。

    ``case_studies/utils/artifact_digest.py`` 在每份产物旁写入 ``<artifact>.digest.json``，
    记录内容哈希、行数和键列。本函数出现之前，没有代码读取这些记录：
    第 02、03 阶段写完后，传递链便中止，上游数值变化无法传入下游身份标识。
    这里弥补的范围很窄，需要说清楚：注册表记录特征集*名称*，却不记录特征*数值*摘要，
    因此若没有代码读取数值，在修正后的特征上训练的模型，
    与在被替换的泄露版本上训练的模型，会产生相同的 training_hash。

    摘要与文件不一致时抛出异常。配套文件*缺失*是否也抛出异常，由调用方选择，
    因为两者代表不同证据。不一致表示数值变化而记录未同步变化，这本身就是缺陷，绝不能接受。
    缺失则表示生成方没有记录，虽无法与无提示的变化区分，
    但配套文件机制出现之前写入的所有产物也都是这种状态。

    返回各产物已核验的摘要，供调用方写入训练规格。
    在 ``require_sidecar=False`` 下跳过的产物，以及 ``values=False`` 下的全部产物，
    不会出现在映射中，而非以空值出现。

    ``values`` 决定检查成本，两种设置回答不同问题。
    启用时，读取 parquet 并为每行计算哈希，这才对应记录的内容摘要；
    摘要与行顺序无关，当且仅当数值变化时才改变。
    未启用时，只比较行数，读取 parquet 元数据即可，无需读取任何列。
    轻量检查无法发现保持行数不变的数值变化，却能发现崩溃造成的情况：
    ``write_artifact`` 先写 parquet，再写配套文件，
    因此重新生成被中断时，新数据旁会保留旧记录，而新数据的行数几乎总会不同。

    ``load_modeling_dataset`` 每次加载都运行轻量检查，
    启用 ``verify_input_digests`` 时运行完整检查；
    ``scripts/verify_artifact_sidecars.py`` 则在重新生成后，对每个案例运行一次完整检查。
    这种划分是出于成本考虑：对 us_equities_panel 特征矩阵计算哈希，
    需要读取数 GB 数据，并排序 6,800 万个行哈希。

    配套文件*缺失*是否抛出异常，由调用方选择，因为存在与不一致代表不同证据。
    缺失表示生成方没有记录，这也是配套机制出现之前写入的所有产物的状态；
    在这些产物重新生成之前强制要求配套文件存在，失败原因会是缺失，而非数值变化。
    这有实测依据，并非假设：2026-08-09，51 份生产产物中有 49 份配套文件，
    两处缺口都在 sp500_options；而 ``ml4t/third-edition-test-data/intermediates``
    下的 CI 测试数据**一份也没有**：cme_futures 为 0/7，etfs 为 0/5，
    fx_pairs 为 0/6，us_equities_panel 为 0/6。
    """
    from case_studies.utils.artifact_digest import read_digest, sidecar_path, value_digest

    verified: dict[str, str] = {}
    problems: list[str] = []
    for name, path in sorted(artifacts.items()):
        side = sidecar_path(path)
        if not side.exists():
            if require_sidecar:
                problems.append(f"{name}: no digest sidecar beside {path.name}")
            continue
        try:
            record = read_digest(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            problems.append(f"{name}: sidecar unreadable ({exc})")
            continue
        recorded = record.get("digest")
        if not recorded:
            problems.append(f"{name}: sidecar records no digest")
            continue

        rows = record.get("n_rows")
        if not values:
            if rows is None:
                continue
            try:
                actual_rows = cast(
                    pl.DataFrame,
                    pl.scan_parquet(path).select(pl.len()).collect(),
                ).item()
            except (OSError, pl.exceptions.PolarsError) as exc:
                problems.append(f"{name}: {path.name} unreadable ({exc})")
                continue
            if int(rows) != int(actual_rows):
                problems.append(
                    f"{name}: {path.name} holds {actual_rows} rows, its sidecar records {rows}"
                )
            continue

        try:
            frame = pl.read_parquet(path)
        except (OSError, pl.exceptions.PolarsError) as exc:
            problems.append(f"{name}: {path.name} unreadable ({exc})")
            continue
        actual = value_digest(frame)
        if actual != recorded:
            problems.append(f"{name}: {path.name} hashes {actual}, its sidecar records {recorded}")
            continue
        if rows is not None and int(rows) != frame.height:
            problems.append(
                f"{name}: {path.name} holds {frame.height} rows, its sidecar records {rows}"
            )
            continue
        verified[name] = recorded

    if problems:
        raise ValueError(
            "input artifacts do not match the digests their producers recorded, so a "
            "training run built on them would carry an identity that does not describe "
            "its inputs: " + "; ".join(problems)
        )
    return verified


def feature_storage_dtype(case_study_id: str) -> pl.DataType:
    """案例存储与拟合特征矩阵时采用的浮点类型。

    默认 ``float64``，除非案例的 ``setup.yaml`` 中通过
    ``features.storage_dtype`` 另行声明。
    按案例声明，是因为只有大型面板需要较窄类型：
    ``nasdaq100_microstructure`` 有 16,098,877 行 × 88 个特征，
    双精度建模数据集为 10.9 GB，单精度为 5.6 GB。
    小型案例用哪种精度都能轻松拟合，缩窄类型只会改变数值，却没有收益。
    """
    # 从仓库读取，不经过会重定向到 ``ML4T_OUTPUT_DIR`` 的 ``get_case_study_dir``。
    # 每个 CI 任务都将该变量指向没有 ``config/`` 的临时目录，
    # 因此经过重定向会使每个案例都落到默认值，
    # 对“案例声明了什么”的问题，无提示地回答“什么也没有”。
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
    if not setup_path.exists():
        return pl.Float64
    declared = (yaml.safe_load(setup_path.read_text()) or {}).get("features", {})
    name = (declared or {}).get("storage_dtype", "float64")
    if name not in {"float32", "float64"}:
        raise ValueError(
            f"{case_study_id}: features.storage_dtype must be float32 or float64, got {name!r}"
        )
    return pl.Float32 if name == "float32" else pl.Float64


def load_modeling_dataset(
    case_study_id: str,
    primary_label: str,
    max_symbols: int = 0,
    symbols: list[str] | None = None,
    verify_input_digests: bool = False,
    columns: Sequence[str] | None = None,
) -> ModelingDataset:
    """加载并连接案例的金融特征、时序特征与标签。

    这是第 11 章及之后所有建模 Notebook 的规范数据加载函数。
    它处理数据结构识别，包括 date 与 timestamp、asset 与 stock_id 或 product，
    以及时序连接键的类型转换和标的池缩减。

    参数
    ----------
    case_study_id : str
        案例标识，例如 "etfs"、"crypto_perps_funding"。
    primary_label : str
        标签文件名主体，例如 "fwd_ret_21d"。
    max_symbols : int, default 0
        为快速开发缩减标的池，0 表示全部标的。
    symbols : list of str, optional
        显式标的白名单。提供后，标的池严格限制为这些标的与实际可用标的的交集，
        并忽略 ``max_symbols``。
        测试用它固定一个保证存在于缩减测试数据中的小标的池，例如 Darts 基础收益序列，
        而不采用 ``max_symbols`` 按历史观测数量选择的方式，
        因为后者可能选中抽样数据集中不存在的标的。
    columns : sequence of str, optional
        要保留的特征列，直接投影到扫描中，使面板从不按完整宽度物化。
        ``max_symbols`` 缩减行轴，本参数缩减列轴；即使调用方需要完整标的池，也可使用它。
        连接键、识别出的日期列和实体列、标签始终加入，
        因此返回数据框包含请求列，以及连接和各折边界所需的列。
        某名称若不在三个产物中的任何一个内，就抛出异常，不会无提示地删除。
        不传入则保留完整宽度。

    返回
    -------
    ModelingDataset
        包含连接后数据集、识别出的数据结构和交叉验证划分的容器。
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

    # 加载产物。声明的存储类型在扫描阶段应用，
    # 因此采用单精度拟合的案例，过程中不会先物化双精度数据。
    storage_dtype = feature_storage_dtype(case_study_id)

    def _narrow(frame: pl.LazyFrame) -> pl.LazyFrame:
        if storage_dtype != pl.Float64:
            narrow = [n for n, t in frame.collect_schema().items() if t == pl.Float64]
            if narrow:
                frame = frame.with_columns([pl.col(c).cast(storage_dtype) for c in narrow])
        return frame

    # 使用扫描而非立即读取。缩减运行必须在面板物化*之前*缩减实体轴，
    # 而知道连接键后才能选择保留哪些实体，因此 collect 等到两者都确定后执行，见下方“标的池缩减”。
    features_lazy = _narrow(pl.scan_parquet(features_path))

    temporal_path = resolve_storage_path(
        case_study_id, temporal_spec, "features/model_based.parquet"
    )
    # 使用扫描而非立即读取。该产物按折组织，大小是特征表的数倍：
    # us_equities_panel 为 6,870 万行，而面板为 990 万行。
    # 每个调用方只需要一折，因此将折筛选谓词下推到扫描，而不持有整份产物。
    temporal = pl.scan_parquet(temporal_path) if temporal_path.exists() else None
    if temporal is not None and storage_dtype != pl.Float64:
        narrow = [n for n, t in temporal.collect_schema().items() if t == pl.Float64]
        if narrow:
            temporal = temporal.with_columns([pl.col(c).cast(storage_dtype) for c in narrow])
    temporal_columns = temporal.collect_schema().names() if temporal is not None else []

    # 标签有意不降低精度。``features.storage_dtype`` 只适用于设计矩阵，
    # 标签是 IC 和所有指标的评估目标；``gbm_fold`` 规定，
    # 无论设计矩阵转换成何种类型，标签始终保持 float64。
    labels_lazy = pl.scan_parquet(label_path)

    label_columns = labels_lazy.collect_schema().names()
    feature_columns = features_lazy.collect_schema().names()

    # 自动识别标签列，即标签文件中的非 ID 列
    label_col = [c for c in label_columns if c not in ID_COLS][0]

    # 从特征中识别日期列
    feature_keys = sorted(set(feature_columns) & ID_COLS)
    date_col = "timestamp" if "timestamp" in feature_keys else "date"
    alt_date = "timestamp" if date_col == "date" else "date"

    # 统一各 DataFrame 的日期列名称
    if alt_date in label_columns and date_col not in label_columns:
        labels_lazy = labels_lazy.rename({alt_date: date_col})
        label_columns = [date_col if c == alt_date else c for c in label_columns]
    if temporal is not None and alt_date in temporal_columns and date_col not in temporal_columns:
        temporal = temporal.rename({alt_date: date_col})
        temporal_columns = [date_col if c == alt_date else c for c in temporal_columns]

    # 识别连接列
    label_keys = sorted(set(label_columns) & ID_COLS)
    join_cols = sorted(set(feature_keys) & set(label_keys))
    entity_cols = [c for c in join_cols if c != date_col]

    # 一次计算供下方两处使用。此前排序的键函数会调用 ``n_unique``，
    # 每次比较都重新统计该列。
    cardinality: dict[str, int] = {}
    if entity_cols:
        cardinality = (
            features_lazy.select([pl.col(c).n_unique().alias(c) for c in entity_cols])
            .collect()
            .row(0, named=True)
        )

    # 排除值恒定的实体列，例如 instrument_id='straddle_30d_atm'；
    # 它们会将全部实体合并成一组，破坏横截面 IC 计算。
    # 注意：join_cols 保留全部共有 ID 列，以保证连接时的数据完整性；
    # entity_cols 单独筛选，仅用于 IC 计算。
    entity_cols = [c for c in entity_cols if cardinality[c] > 1]

    # 按基数降序排列，使不同取值最多的主要实体列位于第一项。
    # 下游用 entity_cols[0] 计算 IC 时这一点很重要，
    # 例如 CME 期货的 'product' 有 30 个值，'position' 只有 3 个。
    entity_cols = sorted(entity_cols, key=lambda c: cardinality[c], reverse=True)

    # 列投影下推到扫描，原因与下方标的池缩减相同：
    # 若调用方拿到数据框后才选列，完整宽度的开销已经发生。
    # ``us_equities_panel`` 的 DML 估计目标只读取连接结果 74 列中的 7 列，
    # 之前峰值却达 17.6 GiB，而这七列只需 0.47 GB。
    #
    # 将请求列与连接及各折边界所需的列取并集，而非只保留字面请求：
    # 没有连接键就无法连接数据框，没有标签就无法建模，没有 ``fold`` 就无法按折替换。
    # 正因需要这个并集，参数应在这里处理，而不是分散到各调用方。
    #
    # 投影不得影响登记的身份标识。下方 ``feature_names`` 从连接后的数据框推导，
    # 在每次登记运行中参与两次哈希：直接作为 ``computation.feature_names``，以及在 ``input_data_spec`` 内。
    # 因此缩减加载列会为传入 ``columns`` 的调用方重新生成运行键，尽管读取的产物和保留的数值完全相同。
    # ``build_modeling_input_lineage`` 在讨论添加 ``feature_dtype`` 时，已从另一方向说明同一规则：
    # 案例声明未变却改变指纹，会使其全部已登记运行失效。
    # 因此在投影缩减列列表之前，先记录面板自身的特征列表，
    # 身份标识读取的是下方的 ``panel_feature_names``。调用方的请求只缩减加载范围，不影响其他内容。
    panel_feature_columns = list(feature_columns)
    panel_temporal_columns = list(temporal_columns)

    if columns is not None:
        requested = list(dict.fromkeys(columns))
        known = set(feature_columns) | set(temporal_columns) | set(label_columns)
        unknown = [c for c in requested if c not in known]
        if unknown:
            raise ValueError(
                f"load_modeling_dataset({case_study_id!r}, {primary_label!r}) was asked for "
                f"columns no artifact carries: {unknown}. The three artifacts carry "
                f"{sorted(known)}."
            )
        keep_cols = set(requested) | set(join_cols) | set(feature_keys) | set(entity_cols)
        keep_cols |= {date_col, label_col}
        feature_columns = [c for c in feature_columns if c in keep_cols]
        features_lazy = features_lazy.select(feature_columns)
        if temporal is not None:
            temporal_columns = [c for c in temporal_columns if c in keep_cols | {"fold"}]
            temporal = temporal.select(temporal_columns)

    # 标的池缩减下推到扫描，而不作用于已生成的面板。
    #
    # 此前缩减位于本函数底部，特征和标签已完整读取并连接，几乎无从节省内存：
    # nasdaq100_microstructure 的 115 个标的只取五个，即标的池的 4.3%，
    # 峰值仍达 39.98 GB，而完整运行是 51.5 GB。
    # 消耗生产运行 78% 资源的预览算不上预览，
    # 这曾使两个最大案例完全无法完成先冒烟测试、再完整运行的循环。
    #
    # 选出的标的池不变。``top_entities`` 按完整面板中的行数给实体排序，
    # 因此这里对两个扫描的仅含键列的内连接统计行数，它与面板包含的行完全一致：
    # 时序连接是对键已去重的数据框作左连接，它和删除 META_LEAK 列的操作都不改变行。
    #
    # 生产运行传入 ``max_symbols=0``，且不提供 ``symbols``，因此两个分支都不触发。
    #
    # 在筛选前确定边界，因为下方各折边界从标签数据框推导，而缩减标的池会改变时间线：
    # ``generate_cv_splits`` 读取传入数据框的唯一时间戳，从 cme_futures 的 30 个品种中删去 25 个，
    # 会移除四个交易时段，使每个折边界提前两个交易时段。
    # 2026-09-06 实测，同一次调用在完整标的池上，第 0 折验证窗口为 2019-01-03..2020-01-02，
    # 五品种预览上却为 2018-12-31..2019-12-30。
    # 下游没有随之移动，因为 ``canonical_window`` 始终读取完整标签 parquet。
    # 回测因此加载规范窗口的价格，预览预测却带有该窗口之外的两个交易时段，
    # ``Strategy._decision_weights`` 会因键位于价格网格之外而拒绝决策产物。
    # #780 之前，缩减发生在两个数据框完整读取之后，此调用本来已看到完整时间线；
    # 将缩减下推到扫描，才使这里变成了缩减后的数据框。
    unreduced_labels_lazy = labels_lazy
    if entity_cols:
        primary_entity = entity_cols[0]
        keep: list | None = None
        if symbols:
            keep = list(symbols)
        elif max_symbols > 0:
            from utils.data_quality import top_entities

            keep = top_entities(
                features_lazy.select(join_cols).join(
                    labels_lazy.select(join_cols), on=join_cols, how="inner"
                ),
                max_symbols,
                primary_entity,
            )
        if keep is not None:
            # implode：直接对相同数据类型的 Series 使用 is_in 会产生歧义，Polars 已弃用这种方式；
            # 这里要表达的是某值是否属于该值集合。
            keep_values = pl.Series(primary_entity, keep).implode()
            features_lazy = features_lazy.filter(pl.col(primary_entity).is_in(keep_values))
            labels_lazy = labels_lazy.filter(pl.col(primary_entity).is_in(keep_values))
            if temporal is not None and primary_entity in temporal_columns:
                temporal = temporal.filter(pl.col(primary_entity).is_in(keep_values))

    features = features_lazy.collect()
    labels = labels_lazy.collect()

    # 以左连接合并金融特征与时序特征，保留全部金融特征行
    temporal_by_fold_pd = None
    _temporal_keys = []
    _temporal_feature_names = []

    if temporal is not None:
        temporal_schema = temporal.collect_schema()
        _temporal_keys = sorted(set(temporal_columns) & set(feature_keys))
        casts = {
            k: features.schema[k]
            for k in _temporal_keys
            if temporal_schema[k] != features.schema[k]
        }
        if casts:
            temporal = temporal.cast(casts)

        if "fold" in temporal_columns:
            # 逐折时序特征。数据集用一折作为占位，以保持数据结构完整；
            # 各折的真实值在折预处理时由 ``fold_temporal_frame`` 替换，
            # 该函数只读取请求的那一折。
            _temporal_feature_names = [
                c for c in temporal_columns if c not in set(_temporal_keys) | {"fold"}
            ]
            fold_ids = sorted(temporal.select(pl.col("fold").unique()).collect()["fold"].to_list())
            placeholder_dedup = (
                temporal.filter(pl.col("fold") == fold_ids[0])
                .drop("fold")
                .unique(subset=_temporal_keys, keep="last")
                .collect()
            )
            dataset = features.join(placeholder_dedup, on=_temporal_keys, how="left", suffix="_t")
            del placeholder_dedup

            # 保持延迟读取。此前在这里物化，才使一次运行同时持有全部折。
            temporal_by_fold_pd = temporal
        else:
            # 不按折组织：每个键一个值，直接连接。
            # 定期重拟合会产生这种形式，任何不按折拟合的阶段也一样。
            #
            # 这里记录名称，原因与按折分支相同：指出面板哪些列来自基于模型的产物。
            # 此前未记录，导致不按折组织的产物报告完全没有模型特征，
            # 尽管相应列实际存在于 `dataset` 中并被使用，却无法回答具体使用了哪些。
            # 此列表的每个调用方也都要求 `temporal_by_fold`，而它在这里仍为 None，
            # 因此补充列表不会改变任何逐折替换。
            _temporal_feature_names = [c for c in temporal_columns if c not in set(_temporal_keys)]
            temporal_dedup = temporal.unique(subset=_temporal_keys, keep="last").collect()
            dataset = features.join(temporal_dedup, on=_temporal_keys, how="left", suffix="_t")
            del temporal_dedup
    else:
        dataset = features

    # 与标签内连接，删除没有标签的行
    dataset = dataset.join(labels, on=join_cols, how="inner")
    # 两个连接输入之后都不会再读取。此前未在这里释放时，函数返回后仍持有三份面板：
    # 连接后的数据集、构建它的特征面板和标签。
    # 在完整 nasdaq100_microstructure 面板上，仅特征面板就有 5.6 GB。
    del features, labels

    # 删除意外进入结果的元数据字段
    drop_cols = [c for c in dataset.columns if c in META_LEAK]
    if drop_cols:
        dataset = dataset.drop(drop_cols)

    # 特征列 = 除 ID 和标签之外的所有列
    feature_names = [c for c in dataset.columns if c not in ID_COLS and c != label_col]

    # 从投影前记录的列列表，重建未投影加载时本应生成的同一列表。
    # 连接按来源顺序先拼左侧列，再拼右侧非键列，因此未投影时的顺序就是三个来源列表依次拼接，
    # 再采用与上方 ``feature_names`` 相同的筛选。
    #
    # 唯一无法重建的情况，是金融特征和模型产物含有同名列：Polars 会给后者加 ``_t`` 后缀，
    # 而带后缀名称的位置无法从来源列表中恢复。
    # 2026-09-11 检查全部八个案例后，未发现这种情况，因此遇到时拒绝，不猜测。
    # 这只在实际进行投影时适用，因为未投影路径直接采用 ``feature_names``，按构造就是精确的。
    if columns is None:
        panel_feature_names = list(feature_names)
    else:
        collisions = sorted(
            (set(panel_feature_columns) & set(panel_temporal_columns)) - set(_temporal_keys)
        )
        if collisions:
            raise ValueError(
                f"{case_study_id}: the financial and model-based artifacts both carry "
                f"{collisions}, so a projected load cannot reconstruct the panel's feature "
                "order and would register an identity that differs from the unprojected "
                "load's. Rename the duplicate column in one artifact, or load without "
                "`columns`."
            )
        ordered = [
            *panel_feature_columns,
            *[c for c in panel_temporal_columns if c not in set(_temporal_keys) | {"fold"}],
            *[c for c in label_columns if c not in set(join_cols)],
        ]
        seen: set[str] = set()
        panel_feature_names = [
            c
            for c in ordered
            if c not in ID_COLS
            and c not in META_LEAK
            and c != label_col
            and not (c in seen or seen.add(c))
        ]

    # 交叉验证划分：从 setup.yaml 显式读取缓冲，支持非标准标签
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    label_buffer = resolve_label_buffer(case_study_id, primary_label, setup)
    # 时长按交易时段还是日历时间计数，由标签声明，不由各调用方猜测：
    # 距期权到期的 `35D` 是日历时间，日频股票面板的 `21D` 则是 21 个交易时段，
    # 时长本身无法区分两者。
    buffer_unit = resolve_label_buffer_unit(case_study_id, primary_label, setup)
    if not label_buffer:
        raise ValueError(
            f"No explicit label buffer found for '{primary_label}' in "
            f"case_studies/{case_study_id}/config/setup.yaml. "
            f"Add buffer to labels.buffer (primary) or labels.variant_buffers (variants)."
        )
    # 折身份属于标签约定。若从连接特征后的数据框推导边界，
    # 预热空值或特征可用性会移动日历，使模型选择与 canonical_window() 不一致。
    splits = generate_cv_splits(
        unreduced_labels_lazy.select(date_col).unique().collect(),
        case_study_id=case_study_id,
        label_buffer=label_buffer,
        outcome_horizon=resolve_label_horizon(case_study_id, primary_label, setup),
        date_col=date_col,
        buffer_unit=buffer_unit,
    )
    temporal_artifact_splits: list[dict[str, Any]] = []
    if temporal_by_fold_pd is not None:
        assert temporal is not None
        validate_temporal_fold_coverage(
            dataset,
            temporal,
            splits,
            date_col=date_col,
        )
        # 产物携带一组按主要标签边界构建的折，上方按 ``fold`` ID 从中选行。
        # 因此，本次加载为第 F 折返回的数值，是使用截至*主要*标签 train_end 的数据拟合的。
        # 若某标签自身的验证开始时间更早，评分所用交易时段就已被其特征见过。
        # 覆盖检查发现不了这一点：产物可以覆盖变体评分的每个日期，却仍在该窗口开始之后的数据上拟合过。
        # 在这里检查，而不放在 Notebook 中，是因为所有模型 Notebook 都通过此调用获取数据；
        # 只检查当前加载的标签，因此开销是一条标签时间线，而非全部时间线。
        from case_studies.utils.cv_window import (
            assert_variant_folds_are_out_of_sample,
            configured_labels,
            temporal_artifact_fold_boundaries,
        )

        configured = configured_labels(case_study_id)
        artifact_label = configured[0] if configured else primary_label
        temporal_artifact_splits = temporal_artifact_fold_boundaries(
            case_study_id,
            artifact_label,
            temporal_path,
        )
        if configured and primary_label != configured[0]:
            assert_variant_folds_are_out_of_sample(
                case_study_id, configured[0], variants=[primary_label]
            )

    # 供库集成使用的 WalkForwardConfig。将以月计的缓冲换算为天，
    # 因为 pd.Timedelta 将 'M' 视为含义不明确。
    wf_horizon = label_buffer
    if wf_horizon and wf_horizon.endswith("M") and wf_horizon[:-1].isdigit():
        wf_horizon = f"{int(wf_horizon[:-1]) * 30}D"
    try:
        cv_config = make_wf_config(
            case_study_id,
            label_horizon=wf_horizon,
            date_col=date_col,
            buffer_unit=buffer_unit,
        )
    except Exception as exc:
        warnings.warn(f"WalkForwardConfig creation failed for {case_study_id}: {exc}", stacklevel=2)
        cv_config = None

    # 识别标签任务类型：回归或分类
    task_type, num_classes, class_values = detect_label_type(label_col, dataset[label_col])

    # 分类标签需同时加载其来源连续收益标签，使 IC 相对于收益而非二元目标计算。
    eval_label_col: str | None = None
    eval_label_path: Path | None = None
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
        # 按相同 join_cols 对评估列内连接，删除缺少评估值的行
        eval_join_cols = sorted(set(eval_labels.columns) & set(dataset.columns) & ID_COLS)
        eval_labels = eval_labels.select([*eval_join_cols, eval_label_col])
        dataset = dataset.join(eval_labels, on=eval_join_cols, how="left")
        # 刷新 feature_names，避免将评估标签字段作为特征
        feature_names = [
            c for c in dataset.columns if c not in ID_COLS and c not in {label_col, eval_label_col}
        ]
        panel_feature_names = [c for c in panel_feature_names if c != eval_label_col]

    input_artifacts = {
        "financial": features_path,
        "label": label_path,
    }
    if temporal_path.exists():
        input_artifacts["model_based"] = temporal_path
    if eval_label_path is not None:
        input_artifacts["eval_label"] = eval_label_path
    # 检查有两种深度，标志选择的是深度，而不是检查与否。
    # 行数比较只读 parquet 元数据，不读任何列，因此始终运行：write_artifact 先写 parquet，
    # 再写配套文件，重新生成被中断时，新数据旁会保留旧记录，行数几乎总会不同。
    # 内容摘要比较才能捕捉行数不变的数值变化，但需要为每行计算哈希；
    # 对 us_equities_panel，每次加载都要读取数 GB 数据并排序 6,800 万个行哈希。
    # scripts/verify_artifact_sidecars.py 在重新生成后对所有产物执行一次同样的工作，
    # 遍历任务应在那个环节承担这项开销。
    verify_artifact_sidecars(
        input_artifacts,
        require_sidecar=verify_input_digests,
        values=verify_input_digests,
    )
    return ModelingDataset(
        dataset=dataset,
        feature_names=feature_names,
        panel_feature_names=panel_feature_names,
        label_col=label_col,
        date_col=date_col,
        entity_cols=entity_cols,
        join_cols=join_cols,
        splits=splits,
        label_buffer=label_buffer,
        case_study_id=case_study_id,
        cv_config=cv_config,
        task_type=task_type,
        num_classes=num_classes,
        class_values=class_values,
        temporal_by_fold=temporal_by_fold_pd,
        temporal_keys=_temporal_keys,
        temporal_feature_names=_temporal_feature_names,
        temporal_artifact_splits=temporal_artifact_splits,
        feature_dtype="float32" if storage_dtype == pl.Float32 else "float64",
        eval_label_col=eval_label_col,
        lineage_inputs={
            "artifacts": input_artifacts,
            "max_symbols": max_symbols,
            "symbols": symbols,
        },
    )


def reduce_to_top_entities(
    dataset: pl.DataFrame,
    primary_entity: str,
    max_symbols: int,
) -> pl.DataFrame:
    """保留行数最多的 ``max_symbols`` 个实体，并列时按名称排序。

    这是建模端调用 :func:`utils.data_quality.top_entities` 的入口。
    该函数是唯一规则，加载函数通过 ``apply_max_symbols`` 使用同一规则。
    两个调用方将相同数据集缩减到相同大小时，必须得到相同标的池，
    否则只有一方选中的标的会缺失时序特征，代码虽正常运行，答案却错误。

    生产运行设置 ``max_symbols=0``，不会执行到这里。
    """
    from utils.data_quality import top_entities

    selected = top_entities(dataset, max_symbols, primary_entity)
    # implode：直接对同类型 Series 使用 is_in 会产生歧义，Polars 已弃用这种方式；
    # 此处要表达的是某值是否属于该值集合。
    return dataset.filter(
        pl.col(primary_entity).is_in(pl.Series(primary_entity, selected).implode())
    )


def _inclusive_end_of(boundary: str) -> pd.Timestamp:
    """扩展配置中的结束*日期*，使其包含该交易时段的全部 K 线。

    ``setup.yaml`` 将 ``holdout_end`` 配置为日期，解析后是该日零点，
    而本模块所有折筛选条件都是 ``timestamp <= val_end``。
    日频面板的 K 线本就在零点，两者一致；日内面板最后一天的每根 K 线却都位于零点*之后*，
    因此整个交易时段会被所有建模路径排除：
    nasdaq100_microstructure 已将 2021-12-31 写入留出折，
    生成端修复时加入了 38,610 行，却没有调用方对其中任何一行评分。

    已包含具体时间的边界按字面含义使用，原样返回，
    因此配置仍可指定交易时段中的某个时刻，包括显式零点。
    这也是读取配置*字符串*而非解析后 Timestamp 的原因：
    "2021-12-31" 与 "2021-12-31 00:00:00" 会解析为同一时刻，
    但只有前者表示整个日期。
    """
    parsed = pd.Timestamp(boundary)
    names_a_time = any(sep in str(boundary) for sep in (" ", "T"))
    if names_a_time or parsed != parsed.normalize():
        return parsed
    return parsed + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)


def append_holdout_fold_if_needed(
    mds: ModelingDataset,
    prediction_split: str,
    case_study_id: str,
) -> None:
    """``prediction_split=='holdout'`` 时，向 ``mds.splits`` 追加留出折。

    边界来自 :func:`case_studies.research.holdout.build_holdout_cv`，这是唯一的边界推导方式。
    本函数曾自行计算，而且计算错误：它设置 ``train_end = val_start = holdout_start``，
    而 ``build_holdout_cv`` 会提前一个标签缓冲停止训练。
    这有两个问题：最后一个训练标签的结果窗口伸入留出集，造成缓冲本应防止的泄露；
    本模块训练掩码的两端又都包含边界，使边界交易时段同时位于同一折的训练集*和*评估集中。
    这样，留出模型在用于评分的交易时段上也进行了拟合，与标签期限多长无关。

    新增折成为第 N+1 折，因此下游遍历 ``mds.splits`` 时，
    每个 (training run, config) 组合会产生一个留出预测集，无需再改训练循环。

    “全部可用历史”是交叉验证各折的 ``min(train_start)``，
    由 :func:`utils.cv_splits.earliest_train_start` 从窗口边界读取。
    本函数此前按列表下标读取，曾在 etfs 中无提示地丢弃三年历史：
    取到 2008-01-02，而最早折的起点是 2005-01-03，因为当时第 0 折是最新一折。
    在 ml4t-diagnostic 0.1.4 下，第 0 折是最早一折，
    ``splits[0]["train_start"]`` 恰好一致。
    这正说明应始终读取边界：顺序变化前正确，变化后也正确。

    具有幂等性：若末尾折已覆盖留出窗口，
    即 val_end 与 setup.yaml 的 holdout_end 一致，则不再追加。

    使用场景：v4 遍历程序第 4 次会话中，nasdaq100 v4 只为胜出配置重新生成留出结果。
    验证遍历保持 ``prediction_split=
    'validation'``，不添加留出折；最后一次重训使用 ``prediction_split='holdout'``。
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
    from case_studies.research.holdout import build_holdout_cv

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
    ho_end_ts = _inclusive_end_of(holdout_end)
    # 检查覆盖留出窗口的任何一折，不限于最后一折：
    # 读取单一位置会增加一处对顺序正确性的依赖，而追加的留出折并非唯一可能出现在末尾的折。
    already_covered = any(
        s.get("val_end") is not None
        and pd.Timestamp(s["val_end"]) == ho_end_ts
        and pd.Timestamp(s["val_start"]) == ho_start_ts
        for s in mds.splits
    )
    if already_covered:
        return
    # 读取标签只为检查结果期限；`build_holdout_cv` 按案例声明的最宽缓冲确定间隔，
    # 因为同一折服务于全部标签。
    derived = build_holdout_cv(
        {"label": str(setup["labels"]["primary"]), "computation": {"cv": {"folds": mds.splits}}},
        case_study=case_study_id,
        timeline=mds.dataset.get_column(mds.date_col).unique().sort().to_list(),
    )
    fold = dict(derived["folds"][0])
    holdout_fold = {
        "fold": len(mds.splits),
        "train_start": pd.Timestamp(fold["train_start"]),
        "train_end": pd.Timestamp(fold["train_end"]),
        "val_start": ho_start_ts,
        "val_end": ho_end_ts,
    }
    mds.splits.append(holdout_fold)
    # input_lineage 为各折集合计算摘要，并在首次访问时缓存。
    # 若调用方在追加之前已读取它，不使缓存失效就会保存一份沿袭信息描述旧折集合的规格，
    # 而该集合已不再存在。
    mds._input_lineage = None  # noqa: SLF001 — 同一模块，此调用负责使该缓存失效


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
    """在所有 config/{model_type}/ 子目录中查找预设 YAML。"""
    matches = list(config_root.glob(f"*/{name}.yaml"))
    return matches[0] if matches else None


def load_configs(
    case_study_id: str,
    label: str,
    family: str,
    *,
    case_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """加载指定标签和模型族的模型配置。

    读取训练清单文件，例如 ``config/training/fwd_ret_21d.yaml``，
    获取该模型族的配置名称列表，然后从
    ``case_studies/config/{model_type}/{config_name}.yaml`` 加载引用的各份预设。

    参数
    ----------
    case_study_id : str
        案例标识，例如 "etfs"。
    label : str
        标签名称，例如 "fwd_ret_21d"，必须对应 ``config/training/`` 中的 YAML 文件。
    family : str
        模型族，例如 "linear"、"gbm"、"deep_learning"。
    case_dir : Path, optional
        读取清单与预设的案例目录。持有 ``Study`` 的调用方传入 ``study.root``，
        该路径在研究打开时就已解析。未传入时，目录来自 ``ML4T_OUTPUT_DIR``。
        这是进程级全局变量，研究打开后仍可能改变：
        只读发布研究在激活时会清除该变量，此后若有操作重新设置它，
        这些读取就会无提示地转向另一组、可能已缩减的清单。

    返回
    -------
    list[dict]
        每个字典包含 config_name、family、library、model_class、params。

    异常
    ------
    ConfigError
        训练清单文件或引用的预设缺失时抛出。
    """
    case_dir = Path(case_dir) if case_dir is not None else get_case_study_dir(case_study_id)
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
    """为一个训练折解析线性预设的构造参数。

    多数预设给出绝对 ``alpha``，原样返回。
    L1 预设（Lasso、ElasticNet）也可指定 ``alpha_frac``，
    即数据推导的退化边界 ``alpha_max`` 的比例；
    ``alpha_max`` 是使全部系数变为零的最小 alpha。
    它根据每折标准化设计矩阵计算，因此 ``alpha_frac`` 会针对各案例、各折
    自动校准正则化网格，使小于 1 的比例总能产生至少一个非零系数。
    这避免低信号案例中硬编码的绝对 alpha 落在 ``alpha_max`` 之上，
    从而使整个 L1 模型族因退化被无提示地丢弃。

    Lasso 的退化边界为 ``max|Xᵀ(y − ȳ)| / n``；
    ElasticNet 则将该量再除以 ``l1_ratio``，因为只有 L1 项控制变量进入模型。

    参数
    ----------
    cfg : dict
        含 ``params`` 字典的预设配置，例如 :func:`load_configs` 的结果。
    X_train, y_train : np.ndarray
        当前折标准化后的训练设计矩阵与目标值。

    返回
    -------
    dict
        已解析 ``alpha``、移除 ``alpha_frac`` 的构造参数。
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
# 交叉验证折预处理
# ---------------------------------------------------------------------------


def validate_temporal_fold_coverage(
    dataset: pl.DataFrame | pd.DataFrame,
    temporal_by_fold: pl.DataFrame | pd.DataFrame,
    splits: list[dict[str, Any]],
    *,
    date_col: str,
    min_date_coverage: float = MIN_TEMPORAL_DATE_COVERAGE,
    max_warmup_fraction: float = MAX_TEMPORAL_WARMUP_FRACTION,
) -> None:
    """某折专属的时序产物未覆盖交叉验证窗口时，使检查失败。

    覆盖范围按不同决策时间戳衡量，而非按实体键衡量。
    时序模型拟合可以合理跳过个别标的，其缺失值由下游填补；
    但缺失整段日期，意味着产物的折 ID 或窗口与规范交叉验证划分不一致。

    时序模型在拟合之前无法输出数值，因此*训练*窗口开头会有预热前缀，
    重新生成也无法消除。训练窗口开头连续未覆盖的日期，
    在不超过窗口 ``max_warmup_fraction`` 比例时可以豁免，并在剩余部分衡量覆盖范围。
    验证窗口没有这种豁免，模型参与评分的每个日期都必须有时序值。
    限制豁免前缀长度，是因为折 ID 已错位的过时产物也会表现为开头缺口，
    但它会占窗口很大一部分，而非正常预热区间。
    """
    if not 0 < min_date_coverage <= 1:
        raise ValueError("min_date_coverage must be in (0, 1]")
    if not 0 <= max_warmup_fraction < 1:
        raise ValueError("max_warmup_fraction must be in [0, 1)")

    if isinstance(dataset, pl.DataFrame):
        dataset_dates = dataset.select(date_col).unique()[date_col].to_pandas()
    else:
        dataset_dates = dataset[date_col].drop_duplicates()
    temporal_pd = temporal_fold_index(temporal_by_fold, date_col).to_pandas()

    dataset_index = pd.DatetimeIndex(pd.to_datetime(dataset_dates, utc=True)).unique().sort_values()
    temporal_pd = temporal_pd.copy()
    temporal_pd[date_col] = pd.to_datetime(temporal_pd[date_col], utc=True)
    available_folds = set(temporal_pd["fold"].dropna().astype(int).unique())
    failures: list[str] = []

    for split in splits:
        fold_id = int(split["fold"])
        if fold_id not in available_folds:
            failures.append(f"fold {fold_id}: artifact fold is missing")
            continue

        fold_dates = pd.DatetimeIndex(
            temporal_pd.loc[temporal_pd["fold"] == fold_id, date_col].unique()
        )
        for window, start_key, end_key in (
            ("train", "train_start", "train_end"),
            ("validation", "val_start", "val_end"),
        ):
            start = pd.Timestamp(split[start_key])
            end = pd.Timestamp(split[end_key])
            start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
            end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
            expected = dataset_index[(dataset_index >= start) & (dataset_index <= end)]
            if len(expected) == 0:
                failures.append(f"fold {fold_id} {window}: dataset window is empty")
                continue
            present = expected.isin(fold_dates)
            warmup = 0
            if window == "train" and present.any() and not present[0]:
                leading = int(present.argmax())
                if leading <= max_warmup_fraction * len(expected):
                    warmup = leading
            scored = present[warmup:]
            covered = int(scored.sum())
            coverage = covered / len(scored)
            if coverage < min_date_coverage:
                excused = f", excusing a {warmup}-date warm-up prefix" if warmup else ""
                failures.append(
                    f"fold {fold_id} {window}: temporal date coverage "
                    f"{covered}/{len(scored)} ({coverage:.1%}){excused}"
                )

    if failures:
        detail = "; ".join(failures)
        raise ValueError(
            "Fold-specific temporal artifact is not aligned with the canonical CV splits: "
            f"{detail}. Regenerate the artifact with generate_cv_splits or migrate its fold IDs."
        )


def validate_temporal_split_geometry(
    requested_splits: list[dict[str, Any]],
    canonical_splits: list[dict[str, Any]],
    temporal_by_fold: pl.DataFrame | pd.DataFrame | None,
) -> None:
    """要求请求采用拟合时序特征时所用的各折边界。"""
    if temporal_by_fold is None:
        return
    fields = ("train_start", "train_end", "val_start", "val_end")
    canonical = {int(split["fold"]): split for split in canonical_splits}
    failures: list[str] = []
    for requested in requested_splits:
        fold = int(requested["fold"])
        fitted = canonical.get(fold)
        if fitted is None:
            failures.append(f"fold {fold} has no fitted temporal artifact geometry")
            continue
        mismatches = [
            field
            for field in fields
            if pd.Timestamp(requested[field]).tz_localize(None)
            != pd.Timestamp(fitted[field]).tz_localize(None)
        ]
        if mismatches:
            failures.append(f"fold {fold} differs in {mismatches}")
    if failures:
        raise ValueError(
            "Custom CV cannot reuse fold-specific temporal features fitted on different "
            f"boundaries: {'; '.join(failures)}. Use canonical folds or regenerate the "
            "temporal artifact for the requested geometry."
        )


def fold_temporal_frame(
    temporal_by_fold: Any,
    fold_id: int,
    *,
    temporal_keys: Sequence[str] | None = None,
    schema: Any = None,
) -> pl.DataFrame:
    """返回某折的时序特征行，以 Polars 形式表示，不受产物当前保存形式影响。

    只保留一处定义，因为从时序产物中选取某折的逻辑曾写过四遍，
    两遍针对 pandas，两遍针对 Polars；多个选择规则副本只能碰巧一致。
    这里也统一决定读取多少产物：传入 :class:`polars.LazyFrame` 时，
    折筛选谓词会下推到扫描，因此一次运行只持有一折的行，而非全部折。

    ``temporal_keys`` 用于去重，按产物写入方的意图保留每个键的最后一行。
    ``schema`` 对应结果要连接到的数据框，连接键会转换为与其匹配的类型；
    否则以不同整数位宽写入的产物将无法匹配任何行，并表现为缺失值，而非错误。
    """
    if temporal_by_fold is None:
        raise ValueError("no temporal artifact to select a fold from")

    if isinstance(temporal_by_fold, pl.LazyFrame):
        frame = temporal_by_fold.filter(pl.col("fold") == fold_id).drop("fold").collect()
    elif isinstance(temporal_by_fold, pl.DataFrame):
        frame = temporal_by_fold.filter(pl.col("fold") == fold_id).drop("fold")
    else:  # pandas，供仍立即构建 DataFrame 的产物与测试使用
        frame = pl.from_pandas(
            temporal_by_fold[temporal_by_fold["fold"] == fold_id].drop(columns=["fold"])
        )

    if temporal_keys:
        frame = frame.unique(subset=list(temporal_keys), keep="last")
    if schema is not None:
        casts = {
            key: schema[key]
            for key in (temporal_keys or [])
            if key in frame.columns and key in schema and frame.schema[key] != schema[key]
        }
        if casts:
            frame = frame.cast(casts)
    return frame


def temporal_fold_index(temporal_by_fold: Any, date_col: str) -> pl.DataFrame:
    """返回产物中不同的 ``(date, fold)`` 组合，不读取特征。

    这就是每项覆盖检查所需的全部内容。
    对延迟加载的产物，列投影会下推到扫描，因此只读取两列，而非整张表。
    """
    columns = [date_col, "fold"]
    if isinstance(temporal_by_fold, pl.LazyFrame):
        return temporal_by_fold.select(columns).unique().collect()
    if isinstance(temporal_by_fold, pl.DataFrame):
        return temporal_by_fold.select(columns).unique()
    return pl.from_pandas(temporal_by_fold[columns].drop_duplicates())


def replace_temporal_columns(
    dataset_pd: pd.DataFrame,
    mask: np.ndarray,
    temporal_by_fold: pd.DataFrame,
    temporal_keys: list[str],
    temporal_feature_names: list[str],
    fold_id: int,
) -> pd.DataFrame:
    """用各折专属值替换数据集切片中的时序特征列。

    返回掩码选中行的副本，其中时序列已被覆盖。
    """
    rows = dataset_pd.loc[mask].copy()
    fold_temp = fold_temporal_frame(
        temporal_by_fold, fold_id, temporal_keys=temporal_keys
    ).to_pandas()

    # 删除旧时序列，再合并当前折的时序特征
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
    """通过填补缺失值和缩放，将数据预处理为训练/验证各折。

    对每个交叉验证划分：按日期范围筛选，删除标签为 NaN 的行，
    用中位数填补缺失特征，然后标准化。返回可用于模型拟合的各折字典列表。

    参数
    ----------
    dataset_pd : pd.DataFrame
        包含特征、标签、日期、实体列的完整 pandas 数据集。
    splits : list[dict]
        滚动前推划分，含 fold、train_start、train_end、val_start、val_end。
    feature_names : list[str]
        特征列名。
    label_col : str
        目标列名。
    date_col : str
        日期/时间戳列名。
    entity_col : str or None
        用于横截面 IC 的实体列，单实体数据为 None。
    temporal_by_fold : pd.DataFrame, optional
        带有 'fold' 列的逐折时序特征。提供后，各折的时序特征列
        会被替换为该折专属值，这些值只在该折训练数据上拟合，不含前视信息。
    temporal_keys : list[str], optional
        时序特征的连接键，例如 ['timestamp', 'symbol']。
    temporal_feature_names : list[str], optional
        每折要替换的时序特征列名。

    返回
    -------
    list[dict]
        每个字典包含 fold、X_train、X_val、y_train、y_val、
        meta（验证元数据 DataFrame）、dates、entities、n_train、n_val。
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
            assert temporal_by_fold is not None
            assert temporal_keys is not None
            assert temporal_feature_names is not None
            train_rows = replace_temporal_columns(
                dataset_pd,
                train_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            val_rows = replace_temporal_columns(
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

        # 按需对训练集抽样；验证集不抽样，样本外 IC 使用完整验证切片。
        # 滚动前推交叉验证结构保持不变，只降低折内训练行密度；随机种子与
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
                "preprocessor": preprocessor,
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
    """预处理单个交叉验证折，填补、缩放并返回数组。

    逻辑与 ``prepare_cv_folds`` 相同，但每次只处理一个划分。
    对一次物化全部折会超出可用内存的大型数据集，应使用本函数。

    接受 Polars 或 pandas DataFrame。传入 Polars 时，
    只将当前折的行转换为 NumPy，避免创建整份数据集的 pandas 副本；
    对 us_equities_panel，该副本约为 5 GB。

    参数
    ----------
    train_sample_frac : float, optional
        保留训练行的比例，1.0 表示全部。
        与 ``folds.iter_raw_folds`` 含义相同：
        验证集绝不抽样，种子与 fold_id 绑定以保证复现。

    若该折为空，即没有训练行或验证行，则返回 None。
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fold_id = split["fold"]
    val_start = split.get("val_start", split.get("test_start"))
    val_end = split.get("val_end", split.get("test_end"))

    _has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    if isinstance(dataset, pl.DataFrame):
        # Polars 路径：直接切片并转换为 NumPy，不经过 pandas。先将字符串划分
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

        # 若有逐折时序特征，则替换相应列
        if _has_fold_temporal:
            assert temporal_by_fold is not None
            assert temporal_keys is not None
            assert temporal_feature_names is not None
            fold_temp_pl = fold_temporal_frame(
                temporal_by_fold,
                fold_id,
                temporal_keys=temporal_keys,
                schema=train_df.schema,
            )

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

        # 验证元数据保留 ID 列，供 IC 计算与预测结果组装使用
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
            assert temporal_by_fold is not None
            assert temporal_keys is not None
            assert temporal_feature_names is not None
            train_rows = replace_temporal_columns(
                dataset,
                train_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            val_rows = replace_temporal_columns(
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

    # 按需对训练集抽样；验证集不抽样，样本外 IC 使用完整验证切片。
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
        "preprocessor": preprocessor,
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
    """根据预测计算分类指标。

    支持二分类和有序多分类标签。``y_score`` 数组是按类别概率计算的期望值，
    即 ``proba @ class_values``，本项目以这种形式保存分类预测。

    二分类 {0, 1}：y_score 就是 p(class=1)。
    取其他类别值的二分类：y_score 由概率线性变换得到。
    有序多分类：y_score 是加权排序分数。

    参数
    ----------
    y_true : np.ndarray
        真实类别标签，整数值与 ``class_values`` 一致。
    y_score : np.ndarray
        预测分数，按类别概率计算的期望值。
    class_values : list
        排序后的不同类别值，例如 [0, 1] 或 [-1, 0, 1]。

    返回
    -------
    dict[str, float]
        指标名称 → 数值。键取决于二分类或多分类任务。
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

        # AUC-PR（平均精确率）单独导入，因为导入可能失败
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
        # 排序分数，并按一类对其余类的方式计算 AUC。
        for c in cv:
            y_bin = (yt == c).astype(int)
            if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                # 分数越高，属于更高类别的可能性越大
                score = ys if c == max(cv) else -ys if c == min(cv) else np.abs(ys)
                auc = float(roc_auc_score(y_bin, score))
                metrics[f"auc_class_{c}"] = auc

    return metrics


def cross_sectional_ic_mean(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    entities: np.ndarray,
    *,
    min_obs: int = 10,
) -> float:
    """在横截面 Spearman IC 有定义的日期上取均值。

    库根据两个 Polars 数据框计算逐日期序列。
    模型评估调用时持有的却是四个对齐的 NumPy 数组，
    这正是 scikit-learn 或 Optuna 目标函数在折内使用的形式，因此这里进行适配。
    这也是本函数的唯一功能，相关系数本身由 `ml4t.diagnostic` 计算。

    某日有价格的实体少于 `min_obs`，或所有预测值相同、所有收益值相同时，
    相关系数无定义。库将其报告为空值；
    `is_finite` 筛选是额外防护，针对环境解析到低于最低要求 0.1.2 的 ml4t-diagnostic：
    旧版本返回 NaN，会污染均值（#493）。

    没有日期的相关系数有定义时，返回 NaN。
    这是对“平均 IC 是多少”的真实回答，区别于表示“已经测量，结果为零”的 0.0。
    """
    # 局部导入：`ml4t.diagnostic` 会间接加载 scikit-learn 的 OpenMP 运行时，
    # 而导入本模块的某些 Notebook 必须先加载梯度提升库。
    # 见 .github/scripts/check_openmp_import_order.py。
    from ml4t.diagnostic.metrics import cross_sectional_ic_series

    ic_per_date = cross_sectional_ic_series(
        pl.DataFrame({"timestamp": dates, "symbol": entities, "prediction": y_pred}),
        pl.DataFrame({"timestamp": dates, "symbol": entities, "forward_return": y_true}),
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=min_obs,
    )
    defined = ic_per_date.drop_nulls("ic").filter(pl.col("ic").is_finite())
    return float(defined["ic"].mean()) if defined.height else float("nan")


# 已弃用的私有别名。三十个 Notebook 单元仍导入这些带前导下划线的名称，
# 下划线使它们看似私有，但各自都是跨模块接口，现在已公开。
# 别名会保留到所有 Notebook 都用公开名称重新执行，确保现有调用方仍可运行；
# 最后一个迁移后再移除。
_replace_temporal_columns = replace_temporal_columns
