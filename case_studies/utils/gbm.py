"""供第 12 章 notebook 和案例模板共用的 GBM 流水线基础设施。

提供以下接口：
- load_gbm_config()：从 YAML 配置文件加载规范参数
- make_model_params()：将规范参数显式映射为各库所需参数
- create_model()：创建未拟合、兼容 sklearn 的 GBM 回归器

用法：
    from case_studies.utils.gbm import load_gbm_config, make_model_params, create_model

    config = load_gbm_config("medium")
    params = make_model_params(config, "lightgbm", "cpu")
"""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

# 必须先于 ml4t.diagnostic 导入 torch。ml4t.diagnostic 会间接加载 Python
# `cuda` 包，后者通过 dlopen 打开较旧的系统 `libcudart.so.12`（12.0.146）并
# 优先完成符号解析，导致随后导入 torch 时出现
# `undefined symbol: cudaGetDriverEntryPointByVersion`。预先导入 torch 可确保
# 使用其自带的 CUDA runtime。`case_studies/utils/latent_factors/__init__.py`
# 和 `model_analysis.py` 采用相同处理方式。
import torch  # noqa: F401
import yaml
from ml4t.diagnostic.metrics import cross_sectional_ic

from utils.config import REPO_ROOT

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
from utils.modeling import RANDOM_SEED, seed_everything

_CONFIGS_DIR = REPO_ROOT / "case_studies" / "_configs" / "gbm"
_MODELING_CONFIG = REPO_ROOT / "case_studies" / "_configs" / "modeling.yaml"

# YAML 文件不可用时采用的后备预设
PRESETS: dict[str, dict[str, Any]] = {
    "light": {
        "n_trees": 200,
        "max_depth": 4,
        "lr": 0.10,
        "l2": 1.0,
        "subsample": 0.8,
        "colsample": 0.8,
        "min_leaf": 20,
    },
    "medium": {
        "n_trees": 500,
        "max_depth": 6,
        "lr": 0.05,
        "l2": 1.0,
        "subsample": 0.8,
        "colsample": 0.8,
        "min_leaf": 20,
    },
    "heavy": {
        "n_trees": 1000,
        "max_depth": 8,
        "lr": 0.01,
        "l2": 1.0,
        "subsample": 0.8,
        "colsample": 0.8,
        "min_leaf": 20,
    },
    "default": {
        "n_trees": 500,
    },
}


def load_gbm_config(preset: str = "medium") -> dict[str, Any]:
    """从 YAML 配置中加载 GBM 规范参数。

    找不到 YAML 文件时，回退到内置 PRESETS。

    参数
    ----
    preset : str
        预设名称（"light"、"medium"、"heavy"）或 YAML 文件路径。

    返回
    ----
    dict
        规范参数（n_trees、max_depth、lr、l2 等）。
    """
    yaml_path = _CONFIGS_DIR / f"{preset}.yaml"
    if yaml_path.exists():
        with open(yaml_path) as f:
            return yaml.safe_load(f)

    if preset in PRESETS:
        return dict(PRESETS[preset])

    raise ValueError(f"Unknown preset '{preset}'. Available: {list(PRESETS.keys())}")


# ---------------------------------------------------------------------------
# 参数转换（显式名称映射）
# ---------------------------------------------------------------------------

PARAM_NAMES: dict[str, dict[str, str]] = {
    "xgboost": {
        "n_trees": "n_estimators",
        "lr": "learning_rate",
        "l1": "reg_alpha",
        "l2": "reg_lambda",
        "colsample": "colsample_bytree",
        "min_leaf": "min_child_weight",
    },
    "lightgbm": {
        "n_trees": "n_estimators",
        "lr": "learning_rate",
        "l1": "reg_alpha",
        "l2": "reg_lambda",
        "colsample": "colsample_bytree",
        "min_leaf": "min_child_samples",
    },
    "catboost": {
        "n_trees": "iterations",
        "lr": "learning_rate",
        "l1": "model_size_reg",
        "l2": "l2_leaf_reg",
        "max_depth": "depth",
        "min_leaf": "min_data_in_leaf",
    },
    "sklearn_hgb": {
        "n_trees": "max_iter",
        "lr": "learning_rate",
        "l2": "l2_regularization",
        "min_leaf": "min_samples_leaf",
        "colsample": "max_features",
    },
}

# 在部分库中没有对应项的规范参数
_SKIP_PARAMS: dict[str, set[str]] = {
    "sklearn_hgb": {"subsample"},
    "catboost": {"colsample"},
}

# 按库缓存 GPU 设备："cuda" 或 None（仅 CPU）
# 不使用 OpenCL（"gpu"），其速度较慢且会使基准测试失真
_BEST_GPU: dict[str, str | None] = {}


def _best_gpu_device(library: str) -> str | None:
    """若指定库在当前系统支持 CUDA，则返回 "cuda"，否则返回 None。

    这里只接受 CUDA，明确排除 OpenCL（device="gpu"）。OpenCL 的运行速度
    可能低几个数量级，容易产生误导性的基准测试结果。
    """
    if library not in _BEST_GPU:
        import numpy as _np

        _X = _np.random.randn(10, 2).astype(_np.float32)
        _y = _np.random.randn(10).astype(_np.float32)

        try:
            if library == "lightgbm":
                import lightgbm as lgb

                lgb.LGBMRegressor(n_estimators=2, device="cuda", verbose=-1).fit(_X, _y)
            elif library == "xgboost":
                import xgboost as xgb

                xgb.XGBRegressor(
                    n_estimators=2, device="cuda", tree_method="hist", verbosity=0
                ).fit(_X, _y)
            _BEST_GPU[library] = "cuda"
        except Exception:
            _BEST_GPU[library] = None
    return _BEST_GPU[library]


# 各库专用的默认参数，不属于规范配置
_LIB_DEFAULTS: dict[str, dict[str, Any]] = {
    "xgboost": {"tree_method": "hist", "random_state": RANDOM_SEED, "verbosity": 0, "n_jobs": -1},
    "lightgbm": {"random_state": RANDOM_SEED, "verbose": -1, "n_jobs": -1},
    "catboost": {
        "bootstrap_type": "Bernoulli",
        "random_seed": RANDOM_SEED,
        "verbose": 0,
        "allow_writing_files": False,
        "thread_count": -1,
    },
    "sklearn_hgb": {"random_state": RANDOM_SEED},
}

# 将规范 objective 映射到各库
_OBJECTIVE_MAP: dict[str, dict[str, str]] = {
    "lightgbm": {
        "mse": "regression",
        "mae": "regression_l1",
        "huber": "huber",
        "binary": "binary",
        "multiclass": "multiclass",
    },
    "xgboost": {
        "mse": "reg:squarederror",
        "mae": "reg:absoluteerror",
        "huber": "reg:pseudohubererror",
        "binary": "binary:logistic",
        "multiclass": "multi:softprob",
    },
    "catboost": {
        "mse": "RMSE",
        "mae": "MAE",
        "huber": "Huber",
        "binary": "Logloss",
        "multiclass": "MultiClass",
    },
}


def make_model_params(
    canonical: dict[str, Any],
    library: str,
    device: str = "cpu",
) -> dict[str, Any]:
    """将规范参数映射为各库专用的关键字参数。

    GPU 覆盖项取自配置中的 ``gpu`` 节，并在 YAML 中明确列出，不依赖隐藏逻辑。

    参数
    ----
    canonical : dict
        规范参数（n_trees、max_depth、lr 等）。
    library : str
        "xgboost"、"lightgbm"、"catboost"、"sklearn_hgb" 之一。
    device : str
        "cpu" 或 "gpu"。

    返回
    ----
    dict
        可直接传给模型构造函数的库专用关键字参数。
    """
    if library not in PARAM_NAMES:
        raise ValueError(f"Unknown library: {library}. Use xgboost/lightgbm/catboost/sklearn_hgb.")

    name_map = PARAM_NAMES[library]
    lib_params: dict[str, Any] = {}

    # 将规范名称映射到库内名称
    skip = _SKIP_PARAMS.get(library, set())
    for k, v in canonical.items():
        if k in ("gpu", "objective"):
            continue  # 单独处理
        if k in skip:
            continue  # 该库没有对应参数
        lib_name = name_map.get(k, k)
        lib_params[lib_name] = v

    # LightGBM：显式设置的 num_leaves 优先于根据 max_depth 推导的值
    if library == "lightgbm":
        if "num_leaves" in canonical:
            lib_params["num_leaves"] = canonical["num_leaves"]
        elif "max_depth" in canonical:
            lib_params["num_leaves"] = 2 ** canonical["max_depth"] - 1

    # 将规范 objective 映射到各库
    if "objective" in canonical and library in _OBJECTIVE_MAP:
        lib_params["objective"] = _OBJECTIVE_MAP[library].get(
            canonical["objective"], canonical["objective"]
        )

    # 各库默认参数
    lib_params.update(_LIB_DEFAULTS.get(library, {}))

    # GPU：设备参数与配置覆盖项，均可在 YAML 中查看
    # 同时接受 "gpu" 和 "cuda"，二者都表示使用 CUDA；不使用 OpenCL
    if device in ("gpu", "cuda"):
        if library in ("xgboost", "lightgbm"):
            gpu_dev = _best_gpu_device(library)
            if gpu_dev:
                lib_params["device"] = gpu_dev
            else:
                raise RuntimeError(
                    f"{library} GPU requested but CUDA is not available. "
                    f"Run with device='cpu' or install {library} with CUDA support."
                )
        elif library == "catboost":
            lib_params["task_type"] = "GPU"
            lib_params["devices"] = "0"

        gpu_overrides = canonical.get("gpu", {}).get(library, {})
        lib_params.update(gpu_overrides)

    return lib_params


# ---------------------------------------------------------------------------
# 模型工厂
# ---------------------------------------------------------------------------


def create_model(
    library: str,
    params: dict[str, Any] | None = None,
    device: str = "cpu",
    gpu_adjustments: bool = True,
    task_type: str = "regression",
):
    """创建未拟合、兼容 sklearn 的 GBM 模型。

    参数
    ----
    library : str
        "xgboost"、"lightgbm"、"catboost"、"sklearn_hgb" 之一。
    params : dict, optional
        规范参数。默认使用 "medium" 预设。
    device : str
        "cpu" 或 "gpu"。
    gpu_adjustments : bool
        为 True 且 device="gpu" 时，应用配置中的 GPU 专用参数。
    task_type : str
        "regression" 或 "classification"。

    返回
    ----
    未拟合、兼容 sklearn 的模型（回归器或分类器）。
    """
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    if params is None:
        params = load_gbm_config("medium")

    effective_device = device if gpu_adjustments else "cpu"
    lib_params = make_model_params(params, library, effective_device)

    if task_type == "classification":
        if library == "sklearn_hgb":
            return HistGradientBoostingClassifier(**lib_params)
        if library == "xgboost":
            return xgb.XGBClassifier(**lib_params)
        if library == "lightgbm":
            return lgb.LGBMClassifier(**lib_params)
        if library == "catboost":
            return cb.CatBoostClassifier(**lib_params)
    else:
        if library == "sklearn_hgb":
            return HistGradientBoostingRegressor(**lib_params)
        if library == "xgboost":
            return xgb.XGBRegressor(**lib_params)
        if library == "lightgbm":
            return lgb.LGBMRegressor(**lib_params)
        if library == "catboost":
            return cb.CatBoostRegressor(**lib_params)

    raise ValueError(f"Unknown library: {library}")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 检查点预测
# ---------------------------------------------------------------------------


def _predict_at_checkpoint(model, X: np.ndarray, n_trees: int, library: str) -> np.ndarray:
    """仅使用已训练模型的前 `n_trees` 棵树进行预测。

    LightGBM、XGBoost 和 CatBoost 支持按部分迭代次数预测；sklearn
    HistGradientBoosting 不支持检查点，因此返回完整模型的预测结果。
    """
    if library == "lightgbm":
        return model.predict(X, num_iteration=n_trees)
    elif library == "xgboost":
        return model.predict(X, iteration_range=(0, n_trees))
    elif library == "catboost":
        return model.predict(X, ntree_end=n_trees)
    else:  # sklearn_hgb 不支持检查点
        return model.predict(X)


def _extract_feature_importance(
    model, feature_names: list[str], library: str, top_n: int = 10
) -> list[tuple[str, float]]:
    """从已拟合模型中提取重要性最高的 N 个特征。"""
    try:
        importances = model.feature_importances_
        if importances is None or len(importances) == 0:
            return []
        pairs = sorted(
            zip(feature_names, importances, strict=False), key=lambda x: abs(x[1]), reverse=True
        )
        return pairs[:top_n]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# 配置驱动的 GBM 训练（供 notebook 调用的公开 API）
# ---------------------------------------------------------------------------


def prepare_gbm_folds(
    dataset_pd,
    splits: list[dict[str, Any]],
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str = "symbol",
    task_type: str = "regression",
    class_values: list | None = None,
    temporal_by_fold=None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    train_sample_frac: float = 1.0,
) -> list[dict[str, Any]]:
    """为 GBM 训练准备各个 CV fold 的数据。

    与线性模型的 fold 不同，GBM fold 具有以下处理：
    - 使用 float32（LightGBM 原生精度）
    - 不做缺失值填补或缩放（GBM 可原生处理 NaN）
    - 分类任务包含重映射后的标签（LightGBM 标签从 0 开始）

    参数
    ----
    dataset_pd : pandas DataFrame
        完整数据集。
    splits : list[dict]
        walk-forward 划分。
    feature_names : list[str]
        特征列名。
    label_col, date_col, entity_col : str
        各字段的列名。
    task_type : str
        "regression" 或 "classification"。
    class_values : list, optional
        分类任务中排序后的唯一类别值。
    temporal_by_fold : pd.DataFrame, optional
        含 'fold' 列的逐 fold 时序特征。
    temporal_keys : list[str], optional
        时序特征的连接键。
    temporal_feature_names : list[str], optional
        每个 fold 中需要替换的时序特征列名。
    train_sample_frac : float, optional
        每个 fold 保留的训练行比例（1.0 表示全部保留）。walk-forward CV
        结构及日期区间保持不变，只降低 fold 内的样本密度。验证集不做抽样，
        OOS IC 始终在完整验证切片上计算。随机种子与 fold_id 绑定，以保证
        可复现性。处理大型数据集且内存或算力受限时可设为小于 1.0，例如
        nasdaq100 分钟线。默认值为 1.0。

    返回
    ----
    list[dict]
        每个字典包含 fold、X_train、y_train、y_train_lgb、X_val、y_val、
        y_val_lgb、dates、entities、n_train、n_val。
    """
    from utils.modeling import _replace_temporal_columns

    dates_series = dataset_pd[date_col]
    entity_series = dataset_pd.get(entity_col)
    is_classification = task_type == "classification" and class_values
    has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    folds = []
    for split in splits:
        fold_id = split["fold"]
        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_start = split.get("val_start", split.get("test_start"))
        val_end = split.get("val_end", split.get("test_end"))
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
            X_train = train_rows[feature_names].values.astype(np.float32)
            y_train = train_rows[label_col].values.astype(np.float32)
            X_val = val_rows[feature_names].values.astype(np.float32)
            y_val = val_rows[label_col].values.astype(np.float32)
            val_dates = val_rows[date_col].values
            del train_rows, val_rows
        else:
            X_train = dataset_pd.loc[train_mask, feature_names].values.astype(np.float32)
            y_train = dataset_pd.loc[train_mask, label_col].values.astype(np.float32)
            X_val = dataset_pd.loc[val_mask, feature_names].values.astype(np.float32)
            y_val = dataset_pd.loc[val_mask, label_col].values.astype(np.float32)
            val_dates = dataset_pd.loc[val_mask, date_col].values

        # 删除标签为 NaN 的样本
        tv = ~np.isnan(y_train)
        vv = ~np.isnan(y_val)
        X_train, y_train = X_train[tv], y_train[tv]
        X_val, y_val = X_val[vv], y_val[vv]
        val_dates = val_dates[vv]
        val_entities = (
            dataset_pd.loc[val_mask, entity_col].values[vv] if entity_series is not None else None
        )

        # 可选的训练集子采样；验证集保持完整，OOS IC 使用完整验证切片
        # 随机种子与 fold_id 绑定，保证结果可复现
        if 0.0 < train_sample_frac < 1.0 and len(X_train) > 0:
            n_keep = max(1, int(len(X_train) * train_sample_frac))
            rng = np.random.default_rng(RANDOM_SEED + fold_id)
            keep_idx = rng.choice(len(X_train), size=n_keep, replace=False)
            keep_idx.sort()  # 保持行顺序
            X_train = X_train[keep_idx]
            y_train = y_train[keep_idx]

        # 分类任务：将标签重映射为从 0 开始，供 LightGBM 使用
        if is_classification:
            y_train_lgb, _ = _remap_labels_for_lgb(y_train.astype(int), class_values)
            y_val_lgb, _ = _remap_labels_for_lgb(y_val.astype(int), class_values)
        else:
            y_train_lgb = y_train
            y_val_lgb = y_val

        folds.append(
            {
                "fold": split["fold"],
                "X_train": X_train,
                "y_train": y_train,
                "y_train_lgb": y_train_lgb,
                "X_val": X_val,
                "y_val": y_val,
                "y_val_lgb": y_val_lgb,
                "dates": val_dates,
                "entities": val_entities,
                "n_train": len(X_train),
                "n_val": len(X_val),
            }
        )

    return folds


def train_gbm_config(
    config: dict[str, Any],
    fold_data: list[dict[str, Any]],
    *,
    feature_names: list[str],
    device: str = "cuda",
    max_bin: int | None = None,
    entity_col: str = "symbol",
    date_col: str = "timestamp",
    task_type: str = "regression",
    class_values: list | None = None,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """使用单个 GBM 配置训练所有 CV fold。

    训练至 max_iterations，在各检查点评估截面 IC，并返回最佳检查点、
    预测结果和学习曲线。

    参数
    ----
    config : dict
        包含 config_name、params、max_iterations、checkpoint_interval 的预设字典。
    fold_data : list[dict]
        prepare_gbm_folds() 的返回结果。
    feature_names : list[str]
        用于提取特征重要性。
    device : str
        "cpu" 或 "cuda"/"gpu"。
    max_bin : int, optional
        覆盖 max_bin（GPU 通常需要设为 63）。
    entity_col, date_col : str
        用于计算 IC 的列名。
    task_type : str
        "regression" 或 "classification"。
    class_values : list, optional
        用于提取分类分数。
    save_dir : Path, optional
        booster 文件的保存目录。

    返回
    ----
    字典包含以下键：
        config_name, best_iter, best_ic, elapsed_s, fold_ics (dict[int, list]),
        learning_curves (list[dict]), predictions (list[dict]), top_features.
    """
    import lightgbm as lgb

    config_name = config["config_name"]
    num_boost_round = config.get("max_iterations", 500)
    checkpoint_interval = config.get("checkpoint_interval", 50)
    is_classification = task_type == "classification" and class_values

    # 根据预设构造 LightGBM 参数
    params = dict(config["params"])
    params["metric"] = "None"
    params["verbosity"] = params.get("verbosity", -1)

    # 设置计算设备
    if device in ("cuda", "gpu"):
        gpu_dev = _best_gpu_device("lightgbm")
        if gpu_dev:
            params["device"] = gpu_dev
    if max_bin is not None:
        params["max_bin"] = max_bin

    # 分类任务：多分类时确保设置 num_class
    if is_classification and class_values and len(class_values) > 2:
        params["num_class"] = len(class_values)

    checkpoints = list(range(checkpoint_interval, num_boost_round + 1, checkpoint_interval))
    if not checkpoints or checkpoints[-1] != num_boost_round:
        checkpoints.append(num_boost_round)

    t0 = time.perf_counter()
    checkpoint_ics: dict[int, list[float]] = {cp: [] for cp in checkpoints}
    all_preds: list[dict] = []
    top_features: list[tuple[str, float]] = []
    booster_dir = save_dir / "boosters" if save_dir else None
    if booster_dir:
        booster_dir.mkdir(parents=True, exist_ok=True)

    for fd in fold_data:
        if fd["n_train"] == 0 or fd["n_val"] == 0:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dtrain = lgb.Dataset(
                fd["X_train"],
                label=fd["y_train_lgb"],
                feature_name=feature_names,
                free_raw_data=False,
            )
            # 每 50 次迭代打印进度，便于跟踪长时间训练
            # 同时输出逐 fold 心跳，处理大型数据集时可确认当前活动 fold
            print(
                f"      fold {fd['fold']}: training "
                f"n_train={fd['n_train']:,} n_val={fd['n_val']:,} "
                f"trees={num_boost_round} num_leaves={params.get('num_leaves', '?')} "
                f"obj={params.get('objective', '?')}",
                flush=True,
            )
            _fold_t0 = time.perf_counter()
            model = lgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                callbacks=[lgb.log_evaluation(period=50)],
            )
            print(
                f"      fold {fd['fold']}: done in {time.perf_counter() - _fold_t0:.0f}s",
                flush=True,
            )

        if booster_dir:
            model.save_model(str(booster_dir / f"fold_{fd['fold']}.txt"))

        # 仅在第一个 fold 提取特征重要性
        if not top_features:
            imp = model.feature_importance(importance_type="gain")
            pairs = sorted(zip(feature_names, imp, strict=False), key=lambda x: x[1], reverse=True)
            top_features = pairs[:10]

        # 在所有检查点执行预测
        for cp in checkpoints:
            raw_preds = model.predict(fd["X_val"], num_iteration=cp)
            if is_classification:
                preds = _extract_gbm_score(raw_preds, class_values, len(fd["X_val"]))
            else:
                preds = raw_preds
            ic_frame = pl.DataFrame(
                {
                    "date": fd["dates"],
                    "symbol": fd["entities"],
                    "y_true": fd["y_val"],
                    "y_pred": preds,
                }
            )
            ic = cross_sectional_ic(
                ic_frame,
                ic_frame,
                pred_col="y_pred",
                ret_col="y_true",
                date_col="date",
                entity_col="symbol",
                min_obs=5,
            )["ic_mean"]
            checkpoint_ics[cp].append(ic)
            all_preds.append(
                {
                    "dates": fd["dates"],
                    "entities": fd["entities"],
                    "y_true": fd["y_val"],
                    "y_pred": preds,
                    "fold": fd["fold"],
                    "n_trees": cp,
                }
            )

        del dtrain, model

    # 按平均 IC 选择最佳检查点
    best_cp = max(
        checkpoints, key=lambda cp: np.mean(checkpoint_ics[cp]) if checkpoint_ics[cp] else -1
    )
    best_ic = float(np.mean(checkpoint_ics[best_cp])) if checkpoint_ics[best_cp] else 0.0
    best_ic_std = float(np.std(checkpoint_ics[best_cp])) if checkpoint_ics[best_cp] else 0.0
    elapsed = time.perf_counter() - t0

    # 学习曲线
    curves = [
        {
            "config": config_name,
            "iteration": cp,
            "ic_mean": float(np.mean(checkpoint_ics[cp])) if checkpoint_ics[cp] else 0.0,
            "ic_std": float(np.std(checkpoint_ics[cp])) if checkpoint_ics[cp] else 0.0,
        }
        for cp in checkpoints
    ]

    # 最佳检查点的逐 fold 指标
    def _fold_ic(e: dict[str, Any]) -> float:
        frame = pl.DataFrame(
            {
                "date": e["dates"],
                "symbol": e["entities"],
                "y_true": e["y_true"],
                "y_pred": e["y_pred"],
            }
        )
        return cross_sectional_ic(
            frame,
            frame,
            pred_col="y_pred",
            ret_col="y_true",
            date_col="date",
            entity_col="symbol",
            min_obs=5,
        )["ic_mean"]

    fold_metrics = [
        {
            "fold_id": e["fold"],
            "ic_mean": _fold_ic(e),
            "n_train": [fd for fd in fold_data if fd["fold"] == e["fold"]][0]["n_train"],
            "n_test": len(e["y_true"]),
        }
        for e in all_preds
        if e["n_trees"] == best_cp
    ]

    gc.collect()

    return {
        "config_name": config_name,
        "best_iter": best_cp,
        "best_ic": best_ic,
        "best_ic_std": best_ic_std,
        "elapsed_s": elapsed,
        "checkpoint_ics": checkpoint_ics,
        "learning_curves": curves,
        "predictions": all_preds,
        "fold_metrics": fold_metrics,
        "top_features": top_features,
    }


def _make_lgb_native_params(canonical: dict[str, Any], device: str) -> dict[str, Any]:
    """将规范配置转换为 lgb.train() 原生参数字典。

    删除 sklearn 专用参数（n_estimators），并关闭内置指标。
    """
    params = make_model_params(canonical, "lightgbm", device)
    params.pop("n_estimators", None)
    params.pop("n_jobs", None)
    params["metric"] = "None"
    params["seed"] = params.pop("random_state", RANDOM_SEED)
    # 原生 API 启用子采样时必须设置 bagging_freq
    if params.get("subsample", 1.0) < 1.0:
        params["bagging_freq"] = 1
    return params


def _remap_labels_for_lgb(y: np.ndarray, class_values: list) -> tuple[np.ndarray, dict]:
    """将类别标签重映射为从 0 开始，供 LightGBM 原生 API 使用。

    例如将 {-1, 0, 1} 映射为 {0, 1, 2}，返回
    (remapped_y, mapping_dict)。
    """
    sorted_vals = sorted(class_values)
    mapping = {v: i for i, v in enumerate(sorted_vals)}
    remapped = np.array([mapping[v] for v in y], dtype=np.int32)
    return remapped, mapping


def _extract_gbm_score(raw_preds: np.ndarray, class_values: list, n_samples: int) -> np.ndarray:
    """从 GBM 分类输出中提取连续分数，用于计算 IC。

    二分类：raw_preds 直接表示 P(class=1)。
    多分类：raw_preds 形状为 (n_samples, n_classes)，返回其期望值。
    """
    sorted_vals = sorted(class_values)
    if len(sorted_vals) == 2:
        # 二分类：LightGBM 原生接口直接返回 P(class=1)
        return raw_preds.ravel()
    # 多分类：raw_preds 形状为 (n_samples, n_classes)
    proba = raw_preds.reshape(n_samples, len(sorted_vals))
    return proba @ np.array(sorted_vals, dtype=np.float64)


def register_gbm_result(
    case_study_id: str,
    result: dict,
    cfg: dict,
    label_col: str,
    n_folds: int,
    *,
    max_bin: int | None = None,
    entry_point: str = "07_gbm",
    date_col: str = "timestamp",
    entity_col: str = "symbol",
    train_sample_frac: float = 1.0,
    prediction_split: str = "validation",
) -> str:
    """将单个 GBM 配置的结果登记到 registry。

    该函数在训练循环内部按配置调用，使每个配置完成训练后立即持久化，
    避免任务中断时丢失全部已完成配置。此约束由记忆文件
    ``feedback_incremental_save_violation.md`` 规定。

    写入 training_run、prediction_set（最佳迭代预测）、
    learning_curves.parquet 和 fold_metrics.parquet。

    返回
    ----
    str
        已登记运行的 training_hash。
    """
    import polars as pl

    from case_studies.utils.registry import (
        build_training_spec,
        get_training_dir,
        register_prediction_set,
        register_training_run,
    )

    spec = build_training_spec(
        cfg["family"],
        cfg["config_name"],
        label_col,
        n_folds=n_folds,
        max_bin=max_bin,
        checkpoint_interval=cfg.get("checkpoint_interval", 50),
        train_sample_frac=train_sample_frac,
    )
    t_hash = register_training_run(
        case_study_id,
        spec=spec,
        entry_point=entry_point,
        elapsed_s=result.get("elapsed_s"),
    )

    # 将最佳检查点预测整理为 DataFrame
    best_preds = [e for e in result["predictions"] if e["n_trees"] == result["best_iter"]]
    if best_preds:
        pred_rows = []
        for e in best_preds:
            n = len(e["y_pred"])
            pred_rows.append(
                pl.DataFrame(
                    {
                        date_col: e["dates"],
                        entity_col: e["entities"] if e["entities"] is not None else ["unknown"] * n,
                        "fold": [e["fold"]] * n,
                        "prediction": e["y_pred"],
                        "actual": e["y_true"],
                    }
                )
            )
        pred_df = pl.concat(pred_rows).to_pandas()
        register_prediction_set(
            case_study_id,
            t_hash,
            split=prediction_split,
            predictions=pred_df,
            metrics={
                "ic_mean": result["best_ic"],
                "ic_std": result["best_ic_std"],
            },
        )

    # 将学习曲线和逐 fold 指标保存到 registry 训练目录
    reg_dir = get_training_dir(case_study_id, spec)
    cfg_curves = list(result.get("learning_curves", []))
    if cfg_curves:
        pl.DataFrame(cfg_curves).write_parquet(reg_dir / "learning_curves.parquet")

    cfg_fold_metrics = result.get("fold_metrics", [])
    if cfg_fold_metrics:
        fm_df = pl.DataFrame(cfg_fold_metrics)
        if "config_name" not in fm_df.columns:
            fm_df = fm_df.with_columns(pl.lit(result["config_name"]).alias("config_name"))
        fm_df.write_parquet(reg_dir / "fold_metrics.parquet")

    return t_hash
