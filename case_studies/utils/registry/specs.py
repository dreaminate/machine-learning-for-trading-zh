"""实验 registry 的 spec 与 hash 辅助函数。"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# 默认随机种子，必须与 utils.modeling.RANDOM_SEED 一致
# 此处保留副本，避免轻量 registry 模块导入包含 torch 等依赖的完整 modeling 栈
DEFAULT_SEED = 42

# 每个训练 spec 的必需字段。强制包含 ``seed``，保证不同随机种子的运行生成不同 hash
_REQUIRED_SPEC_FIELDS = {"family", "label", "seed"}

# ---------------------------------------------------------------------------
# Hash 计算
# ---------------------------------------------------------------------------

HASH_LENGTH = 12


def canonical_json(d: dict) -> str:
    """用于 hash 计算的确定性 JSON 序列化。

    对键排序、移除空白，并统一处理 float 与 None。
    """
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)


def compute_hash(content: str, length: int = HASH_LENGTH) -> str:
    """计算 *content* 的 SHA-256，并截取前 *length* 个十六进制字符。"""
    return hashlib.sha256(content.encode()).hexdigest()[:length]


def _validate_spec(spec: dict) -> dict:
    """确保 spec 包含全部必需字段；缺少 seed 时注入默认值。"""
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
    """根据 spec 字典计算 training_hash。

    校验 ``seed`` 是否存在；缺失时注入默认值。
    """
    spec = _validate_spec(spec)
    return compute_hash(canonical_json(spec))


def prediction_hash_from_parts(
    training_hash: str,
    checkpoint_value: int | None,
    split: str,
) -> str:
    """根据定义预测身份的组成部分计算 prediction_hash。"""
    cp = str(checkpoint_value) if checkpoint_value is not None else "final"
    return compute_hash(f"{training_hash}|{cp}|{split}")


def backtest_hash_from_parts(
    prediction_hash: str,
    strategy_spec: dict,
) -> str:
    """根据 prediction_hash 与策略 spec 计算 backtest_hash。"""
    return compute_hash(f"{prediction_hash}|{canonical_json(strategy_spec)}")


# ---------------------------------------------------------------------------
# Preset 加载器
# ---------------------------------------------------------------------------

_CONFIG_DIR: Path | None = None


def _get_config_dir() -> Path:
    """解析共享配置目录，采用延迟加载并缓存。"""
    global _CONFIG_DIR
    if _CONFIG_DIR is None:
        from utils.paths import REPO_ROOT

        _CONFIG_DIR = REPO_ROOT / "case_studies" / "config"
    return _CONFIG_DIR


def load_preset(family: str, config_name: str) -> dict:
    """加载模型 preset YAML 文件。

    在所有 ``case_studies/config/{model_type}/`` 子目录中查找
    ``{config_name}.yaml``。

    返回字典包含 family、config_name、library、params，并可选包含
    checkpoint_interval、max_iterations。

    preset 不存在时抛出 FileNotFoundError。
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
) -> dict:
    """根据 preset 与案例上下文构建完整训练 spec。

    生成的 spec 可确定性计算 hash，并与现有 registry 数据库中保存的完整格式一致。

    参数
    ----
    family : str
        模型族（gbm、linear、deep_learning、tabular_dl、latent_factors、causal_dml）。
    config_name : str
        与 preset 文件匹配的配置名称，例如 "leaves_15_huber"。
    label : str
        目标标签，例如 "fwd_ret_21d"。
    n_folds : int
        CV fold 数量。
    feature_sets : list[str], optional
        特征集名称。默认为 ["financial", "model_based"]。
    n_epochs : int, optional
        覆盖 DL/TabM/Latent 的 n_epochs；为 None 时使用 preset 默认值。
    max_bin : int, optional
        LightGBM max_bin，GPU 为 63，CPU 为 255；写入 GBM 参数。
    num_class : int, optional
        GBM 多分类任务的类别数。
    checkpoint_interval : int, optional
        覆盖检查点间隔；为 None 时使用 preset 默认值。
    seed : int
        随机种子。
    causal_params : dict, optional
        案例专用因果 DML 参数（treatment、confounders、embargo）。
    extra_params : dict, optional
        合并到 params 字典的附加参数。
    """
    preset = load_preset(family, config_name)

    if feature_sets is None:
        feature_sets = ["financial", "model_based"]

    # 从 preset 参数开始
    params = dict(preset.get("params", {}))

    # 构建 spec 公共字段
    spec: dict = {
        "config_name": config_name,
        "family": family,
        "feature_sets": feature_sets,
        "label": label,
        "library": preset.get("library", ""),
        "n_folds": n_folds,
        "seed": seed,
    }

    # 模型族专用字段
    if family == "gbm":
        spec["max_iterations"] = preset.get("max_iterations", 500)
        spec["checkpoint_interval"] = checkpoint_interval or preset.get("checkpoint_interval", 50)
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

    # 合并附加参数
    if extra_params:
        params.update(extra_params)

    spec["params"] = params

    if 0.0 < train_sample_frac < 1.0:
        spec["train_sample_frac"] = float(train_sample_frac)

    return spec
