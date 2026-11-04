"""用于 DeePM 风格训练和特征的配置 dataclass。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """特征工程超参数。

    默认值与 DeePM 论文中的特征定义一致：
    1. 周期 h in {1, 21, 63, 252} 的波动率标准化收益。
    2. MACD 滤波器参数 (S, L) in {(8, 24), (16, 48), (32, 96)}。
    3. 窗口 l in {21, 252} 的对数价格 z 分数。
    4. 使用252日滚动中位数和 MAD 进行稳健截尾。
    """

    vol_span: int = 63
    vol_eps: float = 1e-8

    ret_horizons: tuple[int, ...] = (1, 21, 63, 252)

    macd_pairs: tuple[tuple[int, int], ...] = ((8, 24), (16, 48), (32, 96))
    macd_renorm_window: int = 252

    zscore_windows: tuple[int, ...] = (21, 252)

    clip_window: int = 252
    clip_k: float = 5.0
    clip_mad_scale: float = 1.48

    include_existence: bool = True

    feature_set: Literal["signal", "raw_momentum"] = "signal"
    raw_momentum_max_horizon: int = 252


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """神经网络策略架构超参数。"""

    d_model: int = 128
    n_heads: int = 4
    dropout: float = 0.4

    lstm_layers: int = 1
    temporal_mha_layers: int = 1

    cross_attention_heads: int = 4
    cross_attention_lag: int = 1

    macro_gnn_heads: int = 4

    asset_embedding_dim: int = 16
    group_embedding_dim: int = 8

    use_group_embedding: bool = True
    use_cost_in_context: bool = True

    vvsn_hidden_dim: int = 128
    adapter_hidden_mult: int = 4


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """训练和目标函数超参数。"""

    seq_len: int = 84
    burn_in: int = 21

    batch_size: int = 64

    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0

    annualization_factor: float = 252.0
    sharpe_eps: float = 1e-8

    # 式（13）中的交易成本缩放系数。
    gamma_cost: float = 0.5

    # 稳健目标（式（31）和式（33））。
    softmin_tau: float = 0.2
    softmin_lambda: float = 0.1

    max_iters: int = 1000
    eval_every: int = 25

    # 验证指标平滑和提前停止。
    metric_ema_alpha: float = 0.45
    metric_min_delta: float = 0.001
    early_stopping_patience: int = 50
    early_stopping_burn_in_iters: int = 50

    seed: int = 7
    device: str = "cpu"


def validate_training_config(cfg: TrainingConfig) -> None:
    """验证损失函数和数据集所需的不变量。"""
    if cfg.seq_len <= 2:
        raise ValueError("seq_len must be > 2")
    if cfg.burn_in < 0 or cfg.burn_in >= cfg.seq_len - 1:
        raise ValueError("burn_in must satisfy 0 <= burn_in < seq_len - 1")
    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if cfg.softmin_tau <= 0.0:
        raise ValueError("softmin_tau must be positive")


def as_tuple(values: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in values)
