"""deepm 各模块共享的小型工具。"""

from __future__ import annotations

import os
import random
from collections.abc import Iterator

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """为 numpy、random 和 torch 设置随机种子。"""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def causal_attention_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """返回供 torch.nn.MultiheadAttention 使用的因果掩码。

    掩码为 True 的位置表示禁止注意（即未来位置）。
    """
    return torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)


def to_float_tensor(x: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32)
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def iter_batches(
    indices: np.ndarray, batch_size: int, *, drop_last: bool = False
) -> Iterator[np.ndarray]:
    """生成索引批次。"""
    n: int = int(indices.shape[0])
    for start in range(0, n, batch_size):
        end = start + batch_size
        if end > n and drop_last:
            break
        yield indices[start:end]
