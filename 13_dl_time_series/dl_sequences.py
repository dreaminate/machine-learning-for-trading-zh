"""第 13 章 notebook 使用的多资产深度学习工具。

本模块提供以下标准函数：
- 通过 `load_modeling_dataset()` 加载案例研究数据（第 11 章及之后各章共用的 API）
- 为 RNN/Transformer/CNN 模型构造序列
- 训练模型并执行提前停止（供多个 notebook 共用）
- 构造基于时间的交叉验证折
- 生成标准化预测输出

用法：
    from dl_sequences import (
        # 数据加载（对 utils/modeling.py 的轻量封装）
        load_dl_dataset,
        # 序列构造
        create_sequences_multi_asset,
        create_patched_sequences_multi_asset,
        # 训练
        train_model,
        # 交叉验证
        create_sequence_folds,
        create_expanding_folds,
        create_train_val_split,
        # 预测
        make_predictions_df,
        save_predictions,
    )

数据集 ID：
    使用标准案例研究 ID（etfs、crypto_perps_funding）或短别名（crypto、etf）。
    别名映射见 DATASET_ALIASES。
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from utils.modeling import ModelingDataset, load_modeling_dataset
from utils.paths import get_case_study_dir

# =============================================================================
# 数据集配置
# =============================================================================

# 标准案例研究 ID（与 case_studies/ 中的目录名一致）
CANONICAL_DATASET_IDS = {
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "cme_futures",
    "us_equities_panel",
    "us_firm_characteristics",
    "fx_pairs",
    "sp500_options",
    "sp500_equity_option_analytics",
}

# 短别名和为向后兼容保留的旧 ID → 标准 ID
DATASET_ALIASES = {
    # 短别名
    "crypto": "crypto_perps_funding",
    "etf": "etfs",
    "algoseek": "nasdaq100_microstructure",
    "futures": "cme_futures",
    "wiki": "us_equities_panel",
    "fx": "fx_pairs",
    # 为向后兼容保留的旧 ID
    "crypto_premium": "crypto_perps_funding",
    "etf_momentum": "etfs",
    "nasdaq100_reversal": "nasdaq100_microstructure",
    "futures_carry": "cme_futures",
    "us_factors": "us_equities_panel",
    "fx_momentum": "fx_pairs",
}

# 各数据集的默认主标签
DEFAULT_LABELS = {
    "etfs": "fwd_ret_21d",
    "crypto_perps_funding": "fwd_ret_8h",
    "nasdaq100_microstructure": "fwd_ret_15m",
    "cme_futures": "fwd_ret_5d",
    "us_equities_panel": "fwd_ret_1d",
    "us_firm_characteristics": "fwd_ret_1m",
    "fx_pairs": "fwd_ret_1d",
    "sp500_options": "fwd_ret_dh_10d",
    "sp500_equity_option_analytics": "fwd_ret_5d",
}


def resolve_dataset_id(dataset: str) -> str:
    """将数据集名称解析为标准案例研究 ID。

    参数：
        dataset：标准 ID（如 'crypto_perps_funding'）、短别名（如 'crypto'），或为向后兼容保留的旧 ID（如 'crypto_premium'）。

    返回：
        标准案例研究 ID。
    """
    if dataset in CANONICAL_DATASET_IDS:
        return dataset
    if dataset in DATASET_ALIASES:
        return DATASET_ALIASES[dataset]
    raise ValueError(
        f"Unknown dataset: {dataset!r}. "
        f"Valid IDs: {sorted(CANONICAL_DATASET_IDS)}. "
        f"Valid aliases: {sorted(DATASET_ALIASES.keys())}"
    )


# =============================================================================
# 数据加载（委托给 utils/modeling.py）
# =============================================================================


def load_dl_dataset(
    dataset: str,
    label: str | None = None,
    max_symbols: int = 0,
) -> ModelingDataset:
    """为深度学习 notebook 加载建模数据集。

    对 `load_modeling_dataset()` 的轻量封装，负责：
    - 解析短别名（如 'crypto' → 'crypto_perps_funding'）
    - 未指定标签时使用默认主标签

    参数：
        dataset：数据集名称（标准 ID 或别名）。
        label：标签文件名（不含扩展名，如 'fwd_ret_8h'）；None 表示使用主标签。
        max_symbols：为加速开发而缩减标的范围；0 表示全部标的。

    返回：
        包含 .dataset、.feature_names、.label_col、.date_col、.entity_cols、.splits 等字段的 ModelingDataset。
    """
    dataset_id = resolve_dataset_id(dataset)
    if label is None:
        label = DEFAULT_LABELS[dataset_id]

    mds = load_modeling_dataset(dataset_id, label, max_symbols=max_symbols)

    n_entities = mds.dataset[mds.entity_cols[0]].n_unique() if mds.entity_cols else 0
    print(
        f"Loaded {dataset_id}: {len(mds.dataset):,} rows, "
        f"{len(mds.feature_names)} features, "
        f"{n_entities} entities, label={mds.label_col}"
    )
    return mds


# =============================================================================
# 序列构造（用于 RNN、Transformer 等）
# =============================================================================


def create_sequences_multi_asset(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    timestamp_col: str = "timestamp",
    symbol_col: str = "symbol",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """为多资产学习构造带标的追踪的序列。

    先按标的分别构造滑动窗口，再合并样本并保留标的身份。每个窗口包含截至目标日期所在行的 `lookback` 行，包括该行。

    参数：
        df：包含特征、目标、标准时间列和资产标的数据框。
        feature_cols：特征列名列表。
        target_col：目标列名称。
        lookback：每个序列中的时间步数。
        timestamp_col：日期/时间戳列名。
        symbol_col：资产标的列名。

    返回：
        (X, y, timestamps, symbols) 元组：
        - X：形状为 (n_samples, lookback, n_features) 的 np.ndarray。
        - y：形状为 (n_samples,) 的 np.ndarray。
        - timestamps：每个样本对应的时间戳数组。
        - symbols：每个样本对应的标的名称数组。
    """
    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    dates_list: list[Any] = []
    symbols_list: list[str] = []

    # 使用 sorted()，而非仅调用 unique()：polars 不会对 unique() 的结果排序，
    # 且每次运行得到的顺序不同。若直接合并，行顺序就会随运行变化，进而改变小批次组成；
    # 因此即使所有随机种子固定，训练结果也无法复现。
    symbols = sorted(df.select(symbol_col).unique().to_series().to_list())

    for symbol in symbols:
        sym_df = df.filter(pl.col(symbol_col) == symbol).sort(timestamp_col)

        # 从第 0 行到第 lookback - 1 行恰好构成一个窗口，日期取最后一行。
        if len(sym_df) < lookback:
            continue

        features = sym_df.select(feature_cols).to_numpy()
        targets = sym_df[target_col].to_numpy()
        timestamps = sym_df[timestamp_col].to_numpy()

        # 窗口终点是目标所在行。
        # `targets[i]` 是标记在 i 上的前向收益，预测当时已能观测到 i 行特征。
        # 比较用的 Ridge 基准展平同一窗口，表格模型直接使用 i 行，Darts 预测器也读取截至 i 的序列。
        # 切片 [i - lookback, i) 会少读一期。
        for i in range(lookback - 1, len(features)):
            X_list.append(features[i - lookback + 1 : i + 1])
            y_list.append(float(targets[i]))
            dates_list.append(timestamps[i])
            symbols_list.append(symbol)

    if not X_list:
        raise ValueError(f"No sequences created. Check lookback={lookback} vs data size.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    timestamps_arr = np.array(dates_list)
    symbols_arr = np.array(symbols_list)

    return X, y, timestamps_arr, symbols_arr


def create_patched_sequences_multi_asset(
    df: pl.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int,
    patch_size: int,
    timestamp_col: str = "timestamp",
    symbol_col: str = "symbol",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """为 Transformer 模型构造 patch 序列。

    将连续时间步分组为 token，作为 Transformer 的输入。

    参数：
        df：包含特征、目标、标准时间列和资产标的数据框。
        feature_cols：特征列名列表。
        target_col：目标列名称。
        lookback：每个序列中的时间步数。
        patch_size：每个 patch 的大小（必须能被 lookback 整除）。
        timestamp_col：日期/时间戳列名。
        symbol_col：资产标的列名。

    返回：
        (X, y, timestamps, symbols) 元组：
        - X：形状为 (n_samples, n_patches, patch_size * n_features) 的 np.ndarray。
        - y、timestamps 和 symbols：与 create_sequences_multi_asset 的返回值相同。
    """
    if lookback % patch_size != 0:
        raise ValueError(f"lookback ({lookback}) must be divisible by patch_size ({patch_size})")

    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    dates_list: list[Any] = []
    symbols_list: list[str] = []

    symbols = df.select(symbol_col).unique().to_series().to_list()
    n_patches = lookback // patch_size

    for symbol in symbols:
        sym_df = df.filter(pl.col(symbol_col) == symbol).sort(timestamp_col)

        # 从第 0 行到第 lookback - 1 行恰好构成一个窗口，日期取最后一行。
        if len(sym_df) < lookback:
            continue

        features = sym_df.select(feature_cols).to_numpy()
        targets = sym_df[target_col].to_numpy()
        timestamps = sym_df[timestamp_col].to_numpy()

        # 与 create_sequences_multi_asset 对齐，窗口包含第 i 行。
        for i in range(lookback - 1, len(features)):
            seq = features[i - lookback + 1 : i + 1]
            patched = seq.reshape(n_patches, patch_size * len(feature_cols))
            X_list.append(patched)
            y_list.append(float(targets[i]))
            dates_list.append(timestamps[i])
            symbols_list.append(symbol)

    if not X_list:
        raise ValueError(f"No sequences created. Check lookback={lookback} vs data size.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    timestamps_arr = np.array(dates_list)
    symbols_arr = np.array(symbols_list)

    return X, y, timestamps_arr, symbols_arr


# =============================================================================
# 交叉验证
# =============================================================================


def create_sequence_folds(
    timestamps: np.ndarray,
    mds: ModelingDataset,
) -> list[dict[str, Any]]:
    """使用 setup.yaml 中的切分为序列数据构造交叉验证折。

    使用 `create_sequences_multi_asset()` 生成的时间戳，将 walk-forward 折边界（来自 mds.splits）映射到序列数据上。确保第 13 章深度学习模型使用与第 11、12 章完全相同的折边界。

    参数：
        timestamps：`create_sequences_multi_asset()` 返回的时间戳数组。
        mds：包含折日期边界的 .splits 字段的 ModelingDataset。

    返回：
        折字典列表，字段包括 'fold_id'、'train_indices' 和 'test_indices'。
    """
    import pandas as pd

    seq_timestamps = pd.to_datetime(timestamps)
    if seq_timestamps.tz is not None:
        seq_timestamps = seq_timestamps.tz_localize(None)

    folds = []
    for split in mds.splits:
        fold_id = split["fold"]
        train_end = pd.Timestamp(split["train_end"])
        val_start = pd.Timestamp(split["val_start"])
        val_end = pd.Timestamp(split["val_end"])
        # 统一时区信息，使其与序列时间戳一致
        if train_end.tz is not None:
            train_end = train_end.tz_localize(None)
            val_start = val_start.tz_localize(None)
            val_end = val_end.tz_localize(None)

        train_mask = seq_timestamps <= train_end
        test_mask = (seq_timestamps >= val_start) & (seq_timestamps <= val_end)

        train_indices = np.where(train_mask)[0].tolist()
        test_indices = np.where(test_mask)[0].tolist()

        if len(train_indices) < 100 or len(test_indices) < 50:
            continue

        folds.append(
            {
                "fold_id": fold_id,
                "train_indices": train_indices,
                "test_indices": test_indices,
                "train_end": train_end,
                "test_start": val_start,
                "test_end": val_end,
            }
        )

    return folds


def create_expanding_folds(
    n_samples: int,
    n_folds: int = 5,
    min_train_size: int = 100,
) -> list[dict[str, Any]]:
    """构造简单的基于时间的扩展窗口折。

    用于无需精确匹配折边界的快速实验。若要获得与第 16 章兼容的结果，请使用 `create_sequence_folds()`。

    参数：
        n_samples：样本总数。
        n_folds：要构造的折数。
        min_train_size：训练集最小规模。

    返回：
        折字典列表，字段包括 'fold_id'、'train_indices' 和 'test_indices'。
    """
    fold_size = n_samples // (n_folds + 1)

    folds = []
    for i in range(n_folds):
        train_end = fold_size * (i + 1)
        test_start = train_end
        test_end = min(train_end + fold_size, n_samples)

        if train_end < min_train_size or test_end <= test_start:
            continue

        folds.append(
            {
                "fold_id": i,
                "train_indices": list(range(train_end)),
                "test_indices": list(range(test_start, test_end)),
            }
        )

    return folds


def create_train_val_split(
    train_indices: list[int],
    val_ratio: float = 0.2,
) -> tuple[list[int], list[int]]:
    """按时间顺序将训练索引拆分为训练集和验证集。"""
    n = len(train_indices)
    val_size = int(n * val_ratio)
    train_end = n - val_size
    return train_indices[:train_end], train_indices[train_end:]


# =============================================================================
# 预测输出
# =============================================================================


def make_predictions_df(
    timestamps: np.ndarray,
    symbols: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    fold_id: int,
    model_id: str,
    horizon: str,
    dataset: str,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
) -> pl.DataFrame:
    """构造标准化的预测结果 DataFrame。"""
    dataset_id = resolve_dataset_id(dataset)

    n = len(timestamps)
    return pl.DataFrame(
        {
            time_col: timestamps,
            asset_col: symbols,
            "y_true": y_true.astype(np.float64),
            "y_score": y_score.astype(np.float64),
            "fold_id": [fold_id] * n,
            "model_id": [model_id] * n,
            "horizon": [horizon] * n,
            "dataset": [dataset_id] * n,
        }
    )


def save_predictions(preds: pl.DataFrame, dataset: str, model_id: str) -> Path:
    """将预测结果保存到案例研究的 models/deep_learning 目录。

    路径：case_studies/{dataset_id}/models/deep_learning/{model_id}_predictions.parquet

    参数：
        preds：预测结果 DataFrame。
        dataset：数据集名称（标准 ID 或别名）。
        model_id：模型标识符。

    返回：
        保存文件的路径。
    """
    dataset_id = resolve_dataset_id(dataset)
    case_dir = get_case_study_dir(dataset_id)
    output_dir = case_dir / "models" / "deep_learning"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{model_id}_predictions.parquet"
    preds.write_parquet(output_path)
    print(f"Saved {len(preds):,} predictions to {output_path}")

    return output_path


def validate_predictions(
    preds: pl.DataFrame,
    require_multi_symbol: bool = True,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
) -> None:
    """验证预测 DataFrame 的结构和内容。"""
    required = {
        time_col,
        asset_col,
        "y_true",
        "y_score",
        "fold_id",
        "model_id",
        "horizon",
        "dataset",
    }
    missing = required - set(preds.columns)
    if missing:
        raise AssertionError(f"Missing columns: {missing}")

    n_symbols = preds[asset_col].n_unique()
    n_folds = preds["fold_id"].n_unique()

    if require_multi_symbol and n_symbols <= 1:
        raise AssertionError(f"Must have multiple symbols, got {n_symbols}")

    if n_folds < 1:
        raise AssertionError("Must have at least one fold")

    null_counts = preds.select(list(required)).null_count()
    total_nulls = null_counts.sum_horizontal().item()
    if total_nulls > 0:
        raise AssertionError(f"Found {total_nulls} null values in required columns")

    datasets = preds["dataset"].unique().to_list()
    for ds in datasets:
        if ds not in CANONICAL_DATASET_IDS:
            print(f"Warning: Non-canonical dataset ID: {ds}")

    print(f"Validated: {len(preds):,} rows, {n_symbols} symbols, {n_folds} folds")


def get_output_path(dataset: str, model_id: str) -> Path:
    """获取预测结果的标准输出路径。"""
    dataset_id = resolve_dataset_id(dataset)
    case_dir = get_case_study_dir(dataset_id, create=False)
    return case_dir / "models" / "deep_learning" / f"{model_id}_predictions.parquet"


def load_predictions(dataset: str, model_id: str) -> pl.DataFrame:
    """从标准位置加载预测结果。"""
    path = get_output_path(dataset, model_id)
    if not path.exists():
        raise FileNotFoundError(f"Predictions not found: {path}")
    return pl.read_parquet(path)


# =============================================================================
# 训练
# =============================================================================


def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    device,
    weight_decay: float = 0.0,
    patience: int = 5,
    log_interval: int = 5,
) -> dict[str, list[float]]:
    """使用提前停止训练 PyTorch 模型。

    使用 AdamW 优化器（当 weight_decay=0 时等同于 Adam），并进行梯度裁剪。模型会被原位修改：返回前通过 `load_state_dict` 加载最佳权重。

    参数：
        model：待训练的 PyTorch nn.Module。
        X_train、y_train：训练数组（NumPy）。
        X_val、y_val：验证数组（NumPy）。
        epochs：最大训练 epoch 数。
        lr：学习率。
        batch_size：小批次大小。
        device：用于计算的 torch.device。
        weight_decay：AdamW 权重衰减（默认 0，即采用普通 Adam 行为）。
        patience：提前停止的耐心值（连续多少个 epoch 未改善）。
        log_interval：每隔多少个 epoch 打印一次进度。

    返回：
        字典，包含逐 epoch 平均值列表 'train_loss' 和 'val_loss'。
    """
    import torch
    import torch.nn as nn

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            optimizer.zero_grad()
            preds = model(X_train_t[batch_idx])
            loss = criterion(preds, y_train_t[batch_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / max(n_batches, 1)
        history["train_loss"].append(avg_train)

        model.eval()
        with torch.no_grad():
            val_sum = 0.0
            val_count = 0
            for i in range(0, len(X_val_t), batch_size):
                xb = X_val_t[i : i + batch_size]
                yb = y_val_t[i : i + batch_size]
                val_preds = model(xb)
                batch_loss = criterion(val_preds, yb).item()
                n_batch = len(xb)
                val_sum += batch_loss * n_batch
                val_count += n_batch
            val_loss = val_sum / max(val_count, 1)
            history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % log_interval == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1}/{epochs}: val_loss={val_loss:.6f}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history
