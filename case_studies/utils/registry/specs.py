"""实验注册表的规格与哈希辅助函数。"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 默认 seed 必须与 utils.modeling.RANDOM_SEED 一致。
# 在此处重复定义，是为了避免轻量级注册表模块导入包含 torch 等依赖的完整建模栈。
DEFAULT_SEED = 42

# 每份训练规格都必须包含的字段。强制要求提供 ``seed``，以确保使用不同随机种子的两次运行
# 始终生成不同哈希。
_REQUIRED_SPEC_FIELDS = {"family", "label", "seed"}

IDENTITY_VERSION = 3
LEGACY_IDENTITY_VERSION = 2
SUPPORTED_IDENTITY_VERSIONS = {LEGACY_IDENTITY_VERSION, IDENTITY_VERSION}
_V2_PROVENANCE_FIELDS = {
    "chapter",
    "config_name",
    "created_at",
    "display_name",
    "entry_point",
    "friendly_name",
    "git_commit",
    "notebook_path",
    "preset_path",
    "runtime",
    "runtime_provenance",
}

# ---------------------------------------------------------------------------
# 哈希计算
# ---------------------------------------------------------------------------

HASH_LENGTH = 12


def _canonical_value(value: Any, *, path: str = "$") -> Any:
    """返回可纳入身份对象的受支持 JSON 值。"""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"canonical values must be finite at {path}")
        return 0.0 if value == 0 else value
    if isinstance(value, Enum):
        return _canonical_value(value.value, path=path)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"canonical mappings require string keys at {path}")
        return {key: _canonical_value(value[key], path=f"{path}.{key}") for key in sorted(value)}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_canonical_value(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    item = getattr(value, "item", None)
    if callable(item):
        converted = item()
        if converted is not value:
            return _canonical_value(converted, path=path)
    raise TypeError(f"unsupported canonical value {type(value).__name__} at {path}")


def canonical_value(value: Any) -> Any:
    """规范化受支持的身份值，并检查其序列化往返结果。"""
    normalized = _canonical_value(value)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    decoded = json.loads(encoded)
    if decoded != normalized:
        raise ValueError("canonical value failed JSON round-trip validation")
    return normalized


def canonical_json(d: dict) -> str:
    """供哈希使用的确定性 JSON 序列化。

    对键排序、不含空白，并一致处理浮点数和 None。
    """
    if not isinstance(d, dict):
        raise TypeError("canonical_json requires a dictionary")
    return json.dumps(
        canonical_value(d),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def compute_hash(content: str, length: int = HASH_LENGTH) -> str:
    """计算 *content* 的 SHA-256，并截取前 *length* 个十六进制字符。"""
    return hashlib.sha256(content.encode()).hexdigest()[:length]


def _validate_spec(spec: dict) -> dict:
    """确保规格包含所有必需字段；若缺少 seed，则补入默认值。"""
    missing = _REQUIRED_SPEC_FIELDS - spec.keys()
    if missing == {"seed"}:
        logger.warning(
            "spec missing 'seed' — injecting default %d. Pass seed explicitly for reproducibility.",
            DEFAULT_SEED,
        )
        spec = {**spec, "seed": DEFAULT_SEED}
    elif missing:
        raise ValueError(f"spec missing required fields: {missing}")
    return spec


def training_hash_from_spec(spec: dict) -> str:
    """根据规格字典计算 training_hash。

    校验 ``seed`` 是否存在（若缺失则补入默认值）。
    """
    spec = _validate_spec(spec)
    if spec.get("identity_version") in SUPPORTED_IDENTITY_VERSIONS:
        return compute_hash(canonical_json(project_training_identity(spec)))
    return compute_hash(canonical_json(spec))


def project_training_identity(spec: dict) -> dict:
    """返回带版本号的语义训练身份投影。"""
    version = spec.get("identity_version")
    if version == IDENTITY_VERSION:
        if spec.get("resolved_spec_schema") != "ml4t.resolved-spec/v1":
            raise ValueError("version-3 identity requires ml4t.resolved-spec/v1")
        computation = canonical_value(spec.get("computation"))
        if not isinstance(computation, dict):
            raise TypeError("resolved computation must be a dictionary")
        return {
            "identity_version": IDENTITY_VERSION,
            "resolved_spec_schema": "ml4t.resolved-spec/v1",
            "family": str(spec["family"]),
            "label": str(spec["label"]),
            "seed": int(spec["seed"]),
            "execution_tier": str(spec["execution_tier"]),
            "computation": computation,
        }
    if version != LEGACY_IDENTITY_VERSION:
        raise ValueError(
            f"identity projection requires identity_version in {sorted(SUPPORTED_IDENTITY_VERSIONS)}"
        )
    projected = {
        key: copy.deepcopy(value) for key, value in spec.items() if key not in _V2_PROVENANCE_FIELDS
    }
    projected["identity_version"] = LEGACY_IDENTITY_VERSION
    return projected


def prediction_hash_from_parts(
    training_hash: str,
    checkpoint_value: int | None,
    split: str,
    *,
    checkpoint_kind: str | None = None,
    identity_version: int | None = None,
) -> str:
    """根据定义预测身份的组成部分计算 prediction_hash。"""
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        if not checkpoint_kind:
            raise ValueError("versioned prediction identity requires checkpoint_kind")
        return compute_hash(
            canonical_json(
                {
                    "checkpoint_kind": checkpoint_kind,
                    "checkpoint_value": checkpoint_value,
                    "identity_version": identity_version,
                    "split": split,
                    "training_hash": training_hash,
                }
            )
        )
    cp = str(checkpoint_value) if checkpoint_value is not None else "final"
    return compute_hash(f"{training_hash}|{cp}|{split}")


# ``backtest_config.metadata`` 下有些来源信息键不得纳入回测哈希：它们记录运行从何处、以何种
# 方式启动，而非策略身份。``preset_path`` 是绝对文件系统路径——宿主机上为
# ``/home/.../base.yaml``，Docker 中则为 ``/app/.../base.yaml``——若纳入哈希，哈希就会
# 失去可移植性：从不同路径重跑扫描会重新计算所有哈希，并悄然在注册表中生成重复记录。在此
# 剔除该键后，单独存储的 ``spec_json`` 仍完整保留来源信息，而哈希不再依赖路径。
_HASH_EXCLUDED_METADATA = ("preset_path",)

# 语料登记后，引擎序列化器开始写入 ``backtest_config`` 中的若干配置键，且取值恰为
# “引擎自身默认值”。
#
# ``ml4t-backtest`` 0.1.6 的 ``to_dict`` 会无条件写出这三个键及其 dataclass 默认值
#（``config.py`` 中 ``lock_notional_update_mode`` 在 :920 声明、:544 赋值，
# ``share_rounding`` 在 :937 声明、:738 赋值；``FeedSpec.vwap_col`` 在
# ``ml4t/specs/market_data.py:71`` 声明为 ``str | None = None``）；``from_dict`` 也会
# 通过相同的默认值读回它们（:1164、:1186，以及 :298 的 ``optional_str``）。因此省略某键
# 与显式填写下方默认值会构造相同的引擎配置。若将二者哈希为不同值，就会为注册表已有的工作
# 另行登记一个身份：仅 ``sp500_equity_option_analytics`` 就有 2,491 组重复记录，且两边
# 制品逐字节相同。只有当键的值等于此默认值时才剔除，其他非默认值仍参与哈希，因此真正不同
# 的配置仍会有各自的身份。
#
# 此处列出的是要剔除的键，而非参与哈希的键。未列出的键均参与哈希；省略其中一个会登记为
# 单独身份——可见且可追溯——而不会合并两个下游无法区分的配置。新增条目必须经过审查，并有
# 同等证据支持：引擎会以此默认值读回该键，因此缺省与填写该值代表同一次运行。
# ``strategy.rebalance.step`` 不符合这一条件，因此有意不列于此——见
# ``tests/test_rebalance_step_identity.py``，其中旧版规格未包含该键，执行步数可能为任意值。
_DEFAULT_ELIDED_CONFIG_KEYS: tuple[tuple[tuple[str, str], Any], ...] = (
    (("account", "lock_notional_update_mode"), "position_legs"),
    (("feed", "vwap_col"), None),
    (("position_sizing", "share_rounding"), "nearest"),
)


def _is_engine_default(value: Any, default: Any) -> bool:
    """判断 *value* 是否为引擎默认值，不跨类型强制转换。

    Python 中 ``False == 0`` 且 ``True == 1``，因此布尔默认值按对象身份比较，其他默认值
    则同时按精确类型和值比较：若默认值为 ``False``，但规格中写入 ``0``，两者是不同的值，
    必须保留各自的身份。
    """
    if default is None:
        return value is None
    if isinstance(default, bool):
        return value is default
    return type(value) is type(default) and value == default


def _hashable_strategy_spec(strategy_spec: dict) -> dict:
    """复制 *strategy_spec*，并剔除不具可移植性的来源信息后用于哈希。"""
    spec = copy.deepcopy(strategy_spec)
    spec.pop("_runtime_backtest_config", None)
    strategy = spec.get("strategy")
    if isinstance(strategy, dict):
        signal = strategy.get("signal")
        if isinstance(signal, dict):
            # ``long_only`` 历来是隐式值。移除显式默认项后，未指定方向的旧规格和当前规格仍
            # 保持同一语义身份；非默认方向仍参与哈希。
            direction = str(signal.get("direction", "long_only")).strip().lower()
            if direction == "long_only":
                signal.pop("direction", None)
    backtest_config = spec.get("backtest_config")
    if isinstance(backtest_config, dict):
        metadata = backtest_config.get("metadata")
        if isinstance(metadata, dict):
            for key in _HASH_EXCLUDED_METADATA:
                metadata.pop(key, None)
        for (section, key), default in _DEFAULT_ELIDED_CONFIG_KEYS:
            block = backtest_config.get(section)
            if isinstance(block, dict) and key in block and _is_engine_default(block[key], default):
                block.pop(key)
    return spec


def backtest_hash_from_parts(
    prediction_hash: str,
    strategy_spec: dict,
    *,
    identity_version: int | None = None,
) -> str:
    """根据 prediction_hash 和策略规格计算 backtest_hash。

    哈希前会剔除不具可移植性的来源信息（见 ``_HASH_EXCLUDED_METADATA``），使同一策略无论
    在何处运行都得到相同哈希；引擎会写出其自身默认值的配置键（见
    ``_DEFAULT_ELIDED_CONFIG_KEYS``）也会省略，避免序列化器开始写入隐式默认值后，整个语料
    的身份哈希随之改变。
    """
    hashable = _hashable_strategy_spec(strategy_spec)
    resolved_version = identity_version or strategy_spec.get("identity_version")
    return backtest_hash_from_hashable(prediction_hash, hashable, identity_version=resolved_version)


def backtest_hash_from_hashable(
    prediction_hash: str,
    hashable: dict,
    *,
    identity_version: int | None = None,
) -> str:
    """对已转换为可哈希视图的策略规格计算哈希。

    此接口供需要使用*不同于当前*转换规则计算地址的调用方使用，例如迁移时需要确定某个存储行
    在某键开始被省略前对应的哈希。若在调用方旁另行实现这段计算逻辑，两处实现就可能逐渐偏离。
    """
    if identity_version in SUPPORTED_IDENTITY_VERSIONS:
        return compute_hash(
            canonical_json(
                {
                    "identity_version": identity_version,
                    "prediction_hash": prediction_hash,
                    "strategy": hashable,
                }
            )
        )
    return compute_hash(f"{prediction_hash}|{canonical_json(hashable)}")


# ---------------------------------------------------------------------------
# 预设加载器
# ---------------------------------------------------------------------------

_CONFIG_DIR: Path | None = None


def _get_config_dir() -> Path:
    """解析共享配置目录（延迟加载并缓存）。"""
    global _CONFIG_DIR
    output_root = os.environ.get("ML4T_OUTPUT_DIR")
    if output_root:
        output_config = Path(output_root) / "config"
        if output_config.is_dir():
            return output_config
    if _CONFIG_DIR is None:
        from utils.paths import REPO_ROOT

        _CONFIG_DIR = REPO_ROOT / "case_studies" / "config"
    return _CONFIG_DIR


def load_preset(family: str, config_name: str) -> dict:
    """加载模型预设 YAML 文件。

    在所有 ``case_studies/config/{model_type}/`` 子目录中搜索
    ``{config_name}.yaml``。

    返回一个字典，包含 family、config_name、library、params 字段，以及可选的
    checkpoint_interval、max_iterations 字段。

    若预设不存在，则抛出 FileNotFoundError。
    """
    import yaml

    from utils.modeling import _enrich_config

    config_dir = _get_config_dir()
    matches = list(config_dir.glob(f"*/{config_name}.yaml"))
    if not matches:
        raise FileNotFoundError(f"No preset found: {config_name}.yaml in {config_dir}/*/")
    with open(matches[0]) as f:
        preset = yaml.safe_load(f)
    return _enrich_config(preset, matches[0])


def build_training_spec(
    family: str,
    config_name: str,
    label: str,
    *,
    n_folds: int,
    feature_sets: list[str] | None = None,
    n_epochs: int | None = None,
    max_bin: int | None = None,
    num_class: int | None = None,
    checkpoint_interval: int | None = None,
    seed: int = DEFAULT_SEED,
    causal_params: dict | None = None,
    extra_params: dict | None = None,
    train_sample_frac: float = 1.0,
    input_lineage: dict | None = None,
) -> dict:
    """根据预设和案例研究上下文构建完整的训练规格。

    生成的规格可确定性地进行哈希，并与现有注册表数据库中存储的完整格式一致。

    参数
    ----------
    family : str
        模型族（gbm、linear、deep_learning、tabular_dl、latent_factors、causal_dml）。
    config_name : str
        与某个预设文件匹配的配置名称（例如 "leaves_15_huber"）。
    label : str
        目标标签（例如 "fwd_ret_21d"）。
    n_folds : int
        CV 数据折数。
    feature_sets : list[str], optional
        特征集名称。默认值：["financial", "model_based"]。
    n_epochs : int, optional
        覆盖 DL/TabM/Latent 的 n_epochs（若为 None 则使用预设默认值）。
    max_bin : int, optional
        LightGBM 的 max_bin（GPU 为 63，CPU 为 255），会添加至 GBM 参数。
    num_class : int, optional
        多分类 GBM 的类别数。
    checkpoint_interval : int, optional
        覆盖检查点间隔（若为 None 则使用预设默认值）。
    seed : int
        随机种子。
    causal_params : dict, optional
        案例研究专用的因果 DML 参数（treatment、confounders、embargo）。
    extra_params : dict, optional
        需要合并到 params 字典中的其他参数。
    input_lineage : dict, optional
        认证案例研究注册表使用的旧版顶层模型输入身份。新调用方应将 ``input_data_spec``
        放入 ``extra_params``。
    """
    preset = load_preset(family, config_name)

    if feature_sets is None:
        feature_sets = ["financial", "model_based"]

    # 从预设参数开始
    params = dict(preset.get("params", {}))

    # 构建规格的公共字段
    spec: dict = {
        "config_name": config_name,
        "family": family,
        "feature_sets": feature_sets,
        "label": label,
        "library": preset.get("library", ""),
        "n_folds": n_folds,
        "seed": seed,
    }
    if input_lineage is not None:
        spec["input_lineage"] = copy.deepcopy(input_lineage)

    # 模型族专用字段
    if family == "gbm":
        spec["max_iterations"] = preset.get("max_iterations", 500)
        spec["checkpoint_interval"] = checkpoint_interval or preset.get("checkpoint_interval", 50)
        if preset.get("huber_alpha_scale") is not None:
            params["huber_alpha_scale"] = preset["huber_alpha_scale"]
        if max_bin is not None:
            params["max_bin"] = max_bin
        if num_class is not None and num_class > 2:
            params["num_class"] = num_class

    elif family in ("deep_learning", "tabular_dl"):
        cp = checkpoint_interval or preset.get("checkpoint_interval", 5)
        spec["checkpoint_interval"] = cp
        if n_epochs is not None:
            spec["n_epochs"] = n_epochs

    elif family == "latent_factors":
        if n_epochs is not None:
            spec["n_epochs"] = n_epochs
        for field in (
            "checkpoint_interval",
            "checkpoint_epochs",
            "n_epochs_unc",
            "n_epochs_moment",
            "n_epochs_cond",
            "burn_in_epochs",
            "beta_n_epochs",
            "beta_checkpoint_interval",
            "beta_checkpoint_epochs",
            "beta_default_checkpoint",
        ):
            value = preset.get(field)
            if value not in (None, (), []):
                spec[field] = value

    elif family == "causal_dml":
        if causal_params:
            params.update(causal_params)

    # 合并其他参数
    if extra_params:
        params.update(extra_params)

    spec["params"] = params

    if 0.0 < train_sample_frac < 1.0:
        spec["train_sample_frac"] = float(train_sample_frac)

    return spec


# 此函数保留在这里，而不放进 `insight_chapter`；后者会在模块顶层导入 torch，以确保 CUDA
# 运行时的加载顺序。读取规格中的折数无需这类依赖；`test-unit-data` 作业没有安装 torch，
# 为了这个函数而在那里导入 torch 会导致作业失败。`insight_chapter` 会重新导出该名称，
# 因此其调用方无需改变。
def declared_fold_count(spec: dict) -> int:
    """返回训练规格声明的折数；未声明时返回 0。

    目前同时存在两种规格形状。身份 v3 将折数嵌套在
    ``computation.expected_prediction_keys`` 下；``build_training_spec`` 仍会生成 v2
    形状——``run_dl_cv`` 使用此形状，且 ``LEGACY_IDENTITY_VERSION`` 仍受支持——它在顶层
    保存 ``n_folds``，完全没有 ``computation`` 键。

    若只读取顶层字段，所有 v3 行都会得到 0；七个活跃注册表中只有四个训练运行例外，其余均为
    v3。会触发此问题的调用方此前都只在各自案例没有可供选择的行时才会执行：CI 夹具改为按标签
    抽样后，`13_dl_time_series/12_case_study_insights` 和
    `14_latent_factors/09_case_study_insights` 首次取得了
    `sp500_equity_option_analytics` 的一行记录，随后两者都对声明了两个折的规格报错：
    "n_folds is not declared"。
    """
    computation = spec.get("computation") or {}
    return int(
        (computation.get("expected_prediction_keys") or {}).get("n_folds")
        or spec.get("n_folds")
        or 0
    )
