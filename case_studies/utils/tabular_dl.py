"""供第 12 章案例模板共用的表格深度学习流水线。

提供以下接口：
- TabMModel：Rank-1 adapter MLP 集成（Gorishniy 等，ICLR 2025）
- run_tabm_cv()：在 epoch 检查点评估 IC 的 walk-forward CV

用法：
    from case_studies.utils.tabular_dl import run_tabm_cv
    from utils.modeling import load_configs

    tabdl_configs = load_configs("etfs", "fwd_ret_21d", "tabular_dl")
    result = run_tabm_cv(dataset_pd, splits, configs=tabdl_configs,
                         n_features=44, feature_names=..., label_col=...)
"""

from __future__ import annotations

import gc
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from ml4t.diagnostic.metrics import cross_sectional_ic
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from case_studies.utils.registry import compute_fold_metrics_from_predictions

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
from utils.modeling import RANDOM_SEED, seed_everything

# ---------------------------------------------------------------------------
# TabM 模型
# ---------------------------------------------------------------------------


class TabMModel(nn.Module):
    """面向表格数据的 Rank-1 adapter MLP 集成模型。

    共享 backbone 配合 M 个 rank-1 缩放向量，以较低成本构造深度集成。
    方法出自 Gorishniy 等（ICLR 2025）。
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 64,
        n_members: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_members = n_members

        # 共享 backbone
        self.backbone = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 各成员独立的 rank-1 adapter，即最后一层隐藏表示的缩放向量
        self.adapters = nn.Parameter(torch.randn(n_members, hidden_dim) * 0.1)

        # 各成员独立的输出头
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(n_members)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)  # 形状：(batch, hidden)
        outputs = []
        for i in range(self.n_members):
            h_adapted = h * self.adapters[i].unsqueeze(0)  # rank-1 缩放
            outputs.append(self.heads[i](h_adapted))
        return torch.stack(outputs, dim=0).mean(dim=0).squeeze(-1)  # 形状：(batch,)


# ---------------------------------------------------------------------------
# 预测辅助函数
# ---------------------------------------------------------------------------


def _predict_in_chunks(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    chunk_size: int = 32768,
) -> np.ndarray:
    """对大型数组分块预测，避免 GPU 内存不足。"""
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), chunk_size):
            batch = torch.FloatTensor(X[start : start + chunk_size]).to(device)
            preds.append(model(batch).cpu().numpy())
    return np.concatenate(preds)


def _run_tabpfn_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    max_samples: int,
    n_ensemble: int,
) -> np.ndarray:
    """在单个 fold 上运行 TabPFN；成功时返回预测，否则抛出异常。"""
    from tabpfn import TabPFNRegressor

    if len(X_train) > max_samples:
        idx = np.random.choice(len(X_train), max_samples, replace=False)
        X_train = X_train[idx]
        y_train = y_train[idx]

    model = TabPFNRegressor(n_estimators=n_ensemble)
    model.fit(X_train, y_train)
    return model.predict(X_val)


# ---------------------------------------------------------------------------
# 训练循环
# ---------------------------------------------------------------------------


def _train_tabm_fold(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_dates: np.ndarray,
    val_entities: np.ndarray | None,
    n_epochs: int,
    batch_size: int,
    checkpoint_interval: int,
    device: torch.device,
) -> tuple[dict[int, float], dict[int, np.ndarray], dict[int, float]]:
    """在单个 fold 上训练 TabM，并保存所有检查点的预测。

    训练完整轮次，不使用 early stopping。每个检查点都保存预测，使调用方可在
    所有 fold 完成后选择最佳 epoch。

    返回 (checkpoint_ics, checkpoint_predictions, epoch_losses)。
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    n_train = len(X_train)

    checkpoint_ics: dict[int, float] = {}
    checkpoint_preds: dict[int, np.ndarray] = {}
    epoch_losses: dict[int, float] = {}

    for epoch in range(1, n_epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        indices = np.random.permutation(n_train)
        for n_batches, start in enumerate(range(0, n_train, batch_size), 1):
            batch_idx = indices[start : start + batch_size]
            X_batch = torch.FloatTensor(X_train[batch_idx]).to(device)
            y_batch = torch.FloatTensor(y_train[batch_idx]).to(device)

            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        epoch_losses[epoch] = avg_loss

        # 在检查点 epoch 评估并保存预测
        if epoch % checkpoint_interval == 0 or epoch == n_epochs:
            val_preds = _predict_in_chunks(model, X_val, device)
            ic_frame = pl.DataFrame(
                {
                    "date": val_dates,
                    "symbol": val_entities,
                    "y_true": y_val,
                    "y_pred": val_preds,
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
            checkpoint_ics[epoch] = ic
            checkpoint_preds[epoch] = val_preds.copy()
            print(
                f"      epoch {epoch:3d}/{n_epochs}: loss={avg_loss:.6f}, IC={ic:+.4f}",
                flush=True,
            )

    return checkpoint_ics, checkpoint_preds, epoch_losses


# ---------------------------------------------------------------------------
# 增量保存与加载辅助函数
# ---------------------------------------------------------------------------


from case_studies.utils.registry.store import flush_fold_predictions


def _load_incremental_preds(incr_dir: Path) -> pl.DataFrame:
    """从各 fold 的增量保存文件中重新组装全部预测。"""
    parquet_files = sorted(incr_dir.glob("*.parquet"))
    if not parquet_files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in parquet_files])


def _load_incremental_preds_for_config(incr_dir: Path, config_name: str) -> pl.DataFrame:
    """从逐 fold 增量保存文件中重新组装单个配置的预测。"""
    parquet_files = sorted(incr_dir.glob(f"{config_name}_fold*.parquet"))
    if not parquet_files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in parquet_files])


# ---------------------------------------------------------------------------
# Registry 接入
# ---------------------------------------------------------------------------


def _register_tabm_config(
    *,
    case_study: str,
    label: str,
    config_name: str,
    n_epochs: int | None,
    best_epoch: int,
    n_folds: int,
    ic_mean: float,
    predictions,
    notebook: str | None = None,
    learning_curves=None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    prediction_split: str = "validation",
) -> str:
    """登记单个 TabM 配置，具体写入委托给 register_epoch_checkpoint。"""
    from case_studies.utils.registry import register_epoch_checkpoint

    return register_epoch_checkpoint(
        case_study,
        family="tabular_dl",
        library="tabm",
        config_name=config_name,
        label=label,
        n_folds=n_folds,
        n_epochs=n_epochs,
        best_epoch=best_epoch,
        ic_mean=ic_mean,
        predictions=predictions,
        learning_curves=learning_curves,
        entry_point=notebook,
        started_at=started_at,
        elapsed_s=elapsed_s,
        prediction_split=prediction_split,
    )


# ---------------------------------------------------------------------------
# CV 主流水线
# ---------------------------------------------------------------------------


def run_tabm_cv(
    dataset_pd: pd.DataFrame,
    splits: list[dict[str, Any]],
    *,
    configs: list[dict[str, Any]],
    n_features: int,
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str = "symbol",
    device: str = "cuda",
    save_dir: Path | None = None,
    register: bool = False,
    case_study: str | None = None,
    notebook: str | None = None,
    temporal_by_fold=None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    force_retrain: bool = False,
    prediction_split: str = "validation",
) -> dict[str, Any]:
    """执行在 epoch 检查点评估 IC 的表格深度学习 walk-forward CV。

    所有训练参数（n_epochs、batch_size、checkpoint_interval）均从各配置字典
    读取。配置字典由 ``load_configs()`` 提供。

    参数
    ----
    dataset_pd : pandas DataFrame
        包含特征、标签、日期和实体列的完整数据集。
    splits : list[dict]
        generate_cv_splits() 生成的 walk-forward 划分。
    configs : list[dict]
        ``load_configs()`` 返回的配置字典。每项必须包含 ``config_name``、
        ``params``（TabM 架构参数或 TabPFN 参数），以及训练参数
        ``n_epochs``、``batch_size``、``checkpoint_interval``。
    n_features : int
        输入特征数，传入 TabM 构造函数。
    feature_names : list[str]
        用作特征的列名。
    label_col : str
        目标列名。
    date_col : str
        日期或时间戳列名。
    entity_col : str
        实体列名，默认为 "symbol"。
    device : str
        "cuda" 或 "cpu"。
    save_dir : Path, optional
        预测结果和指标的保存目录。

    返回
    ----
    字典包含以下键：
        grid_results: list[dict]，按最佳 IC 排序的逐配置结果
        best_config_name: str
        best_epoch: int
        best_ic: float
        predictions: pl.DataFrame，最佳配置的 OOS 预测
        all_predictions: pl.DataFrame，所有配置的预测
        fold_metrics: pl.DataFrame，最佳配置逐 fold 的截面 IC
        all_learning_curves: pl.DataFrame，按 IC × epoch × config 组织的学习曲线
    """
    if register and save_dir is None:
        raise ValueError(
            "register=True requires save_dir for incremental prediction saves. "
            "Pass save_dir=CASE_DIR / 'run_log' / 'training' / 'tabular_dl'"
        )

    # 除非 force_retrain=True，否则过滤掉 training_hash 已完成的配置
    # 这样可避免在整个 sweep 中重复执行已完成任务；调试时可显式覆盖
    if register and case_study and not force_retrain:
        from case_studies.utils.registry import (
            build_training_spec,
            load_prediction_sets,
            training_hash_from_spec,
            training_run_status,
        )

        pending_configs = []
        for cfg in configs:
            try:
                spec = build_training_spec(
                    cfg["family"],
                    cfg["config_name"],
                    label_col,
                    n_folds=len(splits),
                    n_epochs=cfg.get("n_epochs"),
                )
                status = training_run_status(case_study, spec)
                split_rows = load_prediction_sets(
                    case_study,
                    training_hash=training_hash_from_spec(spec),
                    split=prediction_split,
                )
                split_complete = not split_rows.is_empty()
                if status.complete and split_complete:
                    print(
                        f"  SKIP {cfg['config_name']:25s}  ({status.summary()}, split={prediction_split})"
                    )
                    continue
                if status.complete and not split_complete:
                    print(
                        f"  RETRAIN {cfg['config_name']:25s}  missing {prediction_split} predictions"
                    )
                elif status.partial:
                    print(f"  RETRAIN {cfg['config_name']:25s}  partial state: {status.summary()}")
            except Exception as exc:
                print(f"  WARN: skip-check failed for {cfg['config_name']}: {exc}")
            pending_configs.append(cfg)

        if not pending_configs:
            print("All configs already complete — nothing to do.")
            return {
                "grid_results": [],
                "best_config_name": None,
                "best_epoch": 0,
                "best_ic": float("nan"),
                "predictions": pl.DataFrame(),
                "all_predictions": pl.DataFrame(),
                "fold_metrics": pl.DataFrame(),
                "all_learning_curves": pl.DataFrame(),
                "training_log": pl.DataFrame(),
            }
        configs = pending_configs

    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")

    seed_everything(RANDOM_SEED)

    dates_series = dataset_pd[date_col]

    # 预构造逐 fold 数据：按日期筛选，提取 numpy 数组，填补缺失值并缩放
    has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names
    print("Preparing fold data...")
    fold_data = []
    for split in splits:
        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_mask = (dates_series >= split["val_start"]) & (dates_series <= split["val_end"])

        if has_fold_temporal:
            from utils.modeling import _replace_temporal_columns

            train_df = _replace_temporal_columns(
                dataset_pd,
                train_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                split["fold"],
            )
            val_df = _replace_temporal_columns(
                dataset_pd,
                val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                split["fold"],
            )
        else:
            train_df = dataset_pd.loc[train_mask]
            val_df = dataset_pd.loc[val_mask]

        # 删除标签为 NaN 的样本
        train_valid = train_df[label_col].notna()
        val_valid = val_df[label_col].notna()
        train_df = train_df.loc[train_valid]
        val_df = val_df.loc[val_valid]

        if len(train_df) < 100 or len(val_df) < 50:
            print(f"  Fold {split['fold']}: skipped (train={len(train_df)}, val={len(val_df)})")
            continue

        X_train = train_df[feature_names].values.astype(np.float32)
        y_train = train_df[label_col].values.astype(np.float32)
        X_val = val_df[feature_names].values.astype(np.float32)
        y_val = val_df[label_col].values.astype(np.float32)
        val_dates = val_df[date_col].values
        val_entities = val_df[entity_col].values

        # 在每个 fold 内独立填补并缩放
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(imputer.fit_transform(X_train))
        X_val = scaler.transform(imputer.transform(X_val))

        fold_data.append(
            {
                "fold": split["fold"],
                "X_train": X_train,
                "y_train": y_train,
                "X_val": X_val,
                "y_val": y_val,
                "val_dates": val_dates,
                "val_entities": val_entities,
                "n_train": len(X_train),
                "n_val": len(X_val),
            }
        )
        print(f"  Fold {split['fold']}: train={len(X_train):,}  val={len(X_val):,}")

    if not fold_data:
        raise ValueError("No valid folds created. Check data size.")

    # 网格搜索：训练每项配置，在检查点评估并保存全部预测
    # 增量保存：每完成一个 fold × config 组合就将预测写入磁盘
    config_results: list[dict[str, Any]] = []
    all_curves: list[dict] = []
    training_log: list[dict] = []

    # 设置增量保存目录
    incr_dir = save_dir / "_incremental" if save_dir is not None else None
    if incr_dir is not None:
        incr_dir.mkdir(parents=True, exist_ok=True)

    for cfg in configs:
        config_name = cfg["config_name"]
        cfg_params = dict(cfg.get("params", {}))
        cfg_n_epochs = cfg.get("n_epochs", 200)
        cfg_batch_size = cfg.get("batch_size", 4096)
        cfg_checkpoint = cfg.get("checkpoint_interval", 25)
        is_tabpfn = config_name.startswith("tabpfn")

        config_started_at = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        print(f"\n  {config_name}:")

        fold_checkpoint_ics: dict[int, list[float]] = {}
        tabpfn_available = True

        for fd in fold_data:
            fold_t0 = time.perf_counter()
            seed_everything(RANDOM_SEED + fd["fold"])

            if is_tabpfn:
                try:
                    preds = _run_tabpfn_fold(
                        fd["X_train"],
                        fd["y_train"],
                        fd["X_val"],
                        max_samples=cfg_params.get("max_samples", 2000),
                        n_ensemble=cfg_params.get("n_ensemble", 4),
                    )
                    ic_frame = pl.DataFrame(
                        {
                            "date": fd["val_dates"],
                            "symbol": fd["val_entities"],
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
                    fold_checkpoint_ics.setdefault(1, []).append(ic)

                    # 增量保存：将当前 fold 的预测写入磁盘
                    if incr_dir is not None:
                        flush_fold_predictions(
                            incr_dir,
                            config_name,
                            fd["fold"],
                            {1: preds},
                            fd["val_dates"],
                            fd["val_entities"],
                            fd["y_val"],
                            date_col,
                            entity_col,
                        )

                    fold_elapsed = time.perf_counter() - fold_t0
                    training_log.append(
                        {
                            "config": config_name,
                            "fold": fd["fold"],
                            "elapsed_s": round(fold_elapsed, 1),
                            "n_train": fd["n_train"],
                            "n_val": fd["n_val"],
                            "best_ic": round(ic, 4),
                            "n_checkpoints": 1,
                        }
                    )
                    print(f"    Fold {fd['fold']}: IC={ic:+.4f} ({fold_elapsed:.1f}s)")
                except ImportError:
                    if fd == fold_data[0]:
                        print("    TabPFN not installed — skipping")
                    tabpfn_available = False
                    break
                except (RuntimeError, ValueError) as e:
                    if fd == fold_data[0]:
                        print(f"    TabPFN failed: {e}")
                    tabpfn_available = False
                    break
            else:
                # TabM：完成全部训练轮次，并保存所有检查点预测
                tabm_kwargs = {"n_features": n_features, **cfg_params}
                model = TabMModel(**tabm_kwargs)
                checkpoint_ics, checkpoint_preds, epoch_losses = _train_tabm_fold(
                    model=model,
                    X_train=fd["X_train"],
                    y_train=fd["y_train"],
                    X_val=fd["X_val"],
                    y_val=fd["y_val"],
                    val_dates=fd["val_dates"],
                    val_entities=fd["val_entities"],
                    n_epochs=cfg_n_epochs,
                    batch_size=cfg_batch_size,
                    checkpoint_interval=cfg_checkpoint,
                    device=torch_device,
                )

                for ep, ic in checkpoint_ics.items():
                    fold_checkpoint_ics.setdefault(ep, []).append(ic)

                # 增量保存：写入当前 fold 的全部检查点预测
                if incr_dir is not None:
                    flush_fold_predictions(
                        incr_dir,
                        config_name,
                        fd["fold"],
                        checkpoint_preds,
                        fd["val_dates"],
                        fd["val_entities"],
                        fd["y_val"],
                        date_col,
                        entity_col,
                    )

                del model, checkpoint_preds
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                best_ep = max(checkpoint_ics, key=lambda e: checkpoint_ics[e])
                fold_elapsed = time.perf_counter() - fold_t0
                # 提取检查点 epoch 的 loss，写入日志
                loss_at_checkpoints = {
                    str(k): round(epoch_losses.get(k, 0.0), 6)
                    for k in sorted(checkpoint_ics.keys())
                }
                training_log.append(
                    {
                        "config": config_name,
                        "fold": fd["fold"],
                        "elapsed_s": round(fold_elapsed, 1),
                        "n_train": fd["n_train"],
                        "n_val": fd["n_val"],
                        "best_ic": round(checkpoint_ics[best_ep], 4),
                        "n_checkpoints": len(checkpoint_ics),
                        "checkpoint_ics": {str(k): round(v, 4) for k, v in checkpoint_ics.items()},
                        "checkpoint_losses": loss_at_checkpoints,
                    }
                )
                print(
                    f"    Fold {fd['fold']}: best_ep={best_ep}, "
                    f"IC={checkpoint_ics[best_ep]:+.4f} ({fold_elapsed:.1f}s)"
                )

        if is_tabpfn and not tabpfn_available:
            continue

        # 按各 fold 平均 IC 选择当前配置的最佳 epoch
        if fold_checkpoint_ics:
            best_cp = max(
                fold_checkpoint_ics.keys(),
                key=lambda ep: (
                    np.nanmean(fold_checkpoint_ics[ep]) if fold_checkpoint_ics[ep] else -1
                ),
            )
            best_ic_val = float(np.nanmean(fold_checkpoint_ics[best_cp]))
        else:
            best_cp = 0
            best_ic_val = float("nan")

        elapsed = time.perf_counter() - t0
        config_results.append(
            {
                "config_name": config_name,
                "best_epoch": best_cp,
                "best_ic": best_ic_val,
                "elapsed_s": elapsed,
                "started_at": config_started_at,
            }
        )

        cfg_curves_list = []
        for ep, ics in sorted(fold_checkpoint_ics.items()):
            entry = {
                "config": config_name,
                "epoch": ep,
                "ic_mean": float(np.nanmean(ics)),
                "ic_std": float(np.nanstd(ics)) if len(ics) > 1 else 0.0,
            }
            all_curves.append(entry)
            cfg_curves_list.append(entry)

        print(f"    → best_epoch={best_cp}, IC={best_ic_val:+.4f} ({elapsed:.1f}s)")

        # 增量登记：当前配置完成后立即持久化，避免后续中断或重跑时丢失结果
        # 此处采用配置优先的循环结构，执行到这里时当前配置的所有 fold 均已完成
        # 每个 epoch 检查点登记一个 prediction_set，每个 parquet 只含单个 epoch
        # 的预测。首个 epoch 切片通过 _register_tabm_config 登记一次 training_run；
        # 后续 epoch 直接调用 register_prediction_set，避免重复登记 training_run
        if register and case_study and incr_dir is not None:
            try:
                cfg_all_preds = _load_incremental_preds_for_config(incr_dir, config_name)
                if cfg_all_preds.height > 0:
                    from case_studies.utils.registry import register_prediction_set

                    cfg_curves_df = pl.DataFrame(cfg_curves_list) if cfg_curves_list else None
                    epoch_ics = {
                        ep: float(np.nanmean(ics)) for ep, ics in fold_checkpoint_ics.items()
                    }
                    epochs = sorted(cfg_all_preds["epoch"].unique().to_list())

                    # 首个 epoch 同时登记 training_run 和对应 prediction_set
                    first_ep = best_cp if best_cp in epochs else epochs[0]
                    first_slice = cfg_all_preds.filter(pl.col("epoch") == first_ep).drop(
                        "config", "epoch"
                    )
                    t_hash = _register_tabm_config(
                        case_study=case_study,
                        label=label_col,
                        config_name=config_name,
                        n_epochs=cfg.get("n_epochs"),
                        best_epoch=int(first_ep),
                        n_folds=len(fold_data),
                        ic_mean=epoch_ics.get(first_ep, best_ic_val),
                        predictions=first_slice,
                        notebook=notebook,
                        learning_curves=cfg_curves_df,
                        started_at=config_started_at,
                        elapsed_s=elapsed,
                        prediction_split=prediction_split,
                    )

                    # 其余 epoch 只登记 prediction_set
                    for ep in epochs:
                        if ep == first_ep:
                            continue
                        ep_slice = cfg_all_preds.filter(pl.col("epoch") == ep).drop(
                            "config", "epoch"
                        )
                        register_prediction_set(
                            case_study,
                            training_hash=t_hash,
                            checkpoint_value=int(ep),
                            checkpoint_kind="epoch",
                            split=prediction_split,
                            predictions=ep_slice,
                            metrics={"ic_mean": epoch_ics.get(ep, float("nan"))},
                        )
                    print(
                        f"    registered {config_name} incrementally ({len(epochs)} per-epoch slices)"
                    )
            except Exception as exc:
                print(f"    WARN: incremental registration failed for {config_name}: {exc}")

        gc.collect()

    if not config_results:
        raise ValueError("No configs completed successfully.")

    # 选择最佳配置
    config_results.sort(
        key=lambda r: r["best_ic"] if not np.isnan(r["best_ic"]) else -999,
        reverse=True,
    )
    best_result = config_results[0]
    best_config_name = best_result["config_name"]
    best_epoch = best_result["best_epoch"]
    best_ic = best_result["best_ic"]

    print(f"\n  Best: {best_config_name} @ epoch {best_epoch} (IC={best_ic:+.4f})")

    # 从增量保存文件中重新组装全部预测
    all_predictions = _load_incremental_preds(incr_dir) if incr_dir is not None else pl.DataFrame()

    # 提取最佳配置在最佳 epoch 的预测
    if all_predictions.height > 0:
        best_preds_df = all_predictions.filter(
            (pl.col("config") == best_config_name) & (pl.col("epoch") == best_epoch)
        )
        predictions = best_preds_df.with_columns(
            pl.lit(best_config_name).alias("model_id"),
        ).drop("config", "epoch")
    else:
        predictions = pl.DataFrame()

    learning_curves = pl.DataFrame(all_curves) if all_curves else pl.DataFrame()
    training_log_df = pl.DataFrame(training_log) if training_log else pl.DataFrame()

    # 保存最终输出
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if predictions.height > 0:
            predictions.write_parquet(save_dir / "predictions.parquet")
        if all_predictions.height > 0:
            all_predictions.write_parquet(save_dir / "all_predictions.parquet")
        if learning_curves.height > 0:
            learning_curves.write_parquet(save_dir / "learning_curves.parquet")
        if training_log_df.height > 0:
            training_log_df.write_parquet(save_dir / "training_log.parquet")
        print(f"  Saved to {save_dir}")

    # 登记到统一 registry
    # 各配置已在上方训练循环中增量登记，位置在计算 best_epoch 后的 `register`
    # 代码块。原批量登记逻辑已移除，以免重复写入。每项配置的全部 fold 完成后
    # 会立即持久化 training_hash，避免中断时丢失已完成工作

    return {
        "grid_results": config_results,
        "best_config_name": best_config_name,
        "best_epoch": best_epoch,
        "best_ic": best_ic,
        "predictions": predictions,
        "all_predictions": all_predictions,
        "fold_metrics": compute_fold_metrics_from_predictions(
            all_predictions,
            best_config_name,
            best_epoch,
            date_col=date_col,
        ),
        "all_learning_curves": learning_curves,
        "training_log": training_log_df,
    }
