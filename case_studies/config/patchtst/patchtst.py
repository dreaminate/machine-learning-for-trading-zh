"""PatchTST：采用分块处理和通道独立 Transformer 的时间序列模型。

该模型来自 Nie、Nguyen、Sinthong 和 Kalagnanam（2023）的论文 *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*，
发表于 ICLR 2023。

论文中的 PatchTST 与简单的“将输入分词后交给 Transformer”基线相比，具有两个结构特点：

1. **通道独立分块。** 每个特征通道都被视为独立的一元序列，并通过同一组共享 Transformer 权重处理。编码器内部不会混合不同通道。
   本文件调用作者仓库中的 ``PatchTST_backbone``，以精确保留这一结构。
2. **RevIN（可逆实例归一化）。** 在进入主干网络前，去除每个样本、每个通道的统计量；之后再加回，使模型对分布变化具有稳健性。
   当 ``revin=True`` 时，引用的主干网络会完成此处理。

此外，论文采用**重叠分块**（stride < patch_len）和**展平后接线性层**的预测头，而非全局平均池化。

主干网络之上的适配层：
- 主干网络返回 ``(batch, n_vars, target_window)``。对于横截面标量回归，我们将 ``target_window=1``，
  再通过 ``Linear(n_vars -> 1)`` 将各通道输出投影为一个标量。

参考实现取自 https://github.com/yuqinie98/PatchTST（MIT License），放在 ``_reference/`` 中，并调整了导入路径。
RevIN 实现取自 https://github.com/ts-kim/RevIN（MIT License）。

保留供工厂调用的接口：
  PatchTST(n_features: int, lookback: int, patch_size: int = 16, ...)
  forward(x: (batch, seq_len, n_features)) -> (batch,)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from case_studies.config.patchtst._reference import PatchTST_backbone


class PatchTST(nn.Module):
    """PatchTST 通道独立回归器。

    在论文作者的 ``PatchTST_backbone`` 外封装标量回归头。默认启用 RevIN；分块相互重叠，stride=patch_size/2。
    """

    def __init__(
        self,
        n_features: int,
        lookback: int,
        patch_size: int = 16,
        stride: int | None = None,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        revin: bool = True,
        affine: bool = True,
        subtract_last: bool = False,
        padding_patch: str = "end",
    ):
        super().__init__()

        if stride is None:
            stride = max(1, patch_size // 2)
        if d_ff is None:
            d_ff = d_model * 4

        self.backbone = PatchTST_backbone(
            c_in=n_features,
            context_window=lookback,
            target_window=1,
            patch_len=patch_size,
            stride=stride,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            attn_dropout=attn_dropout,
            dropout=dropout,
            revin=revin,
            affine=affine,
            subtract_last=subtract_last,
            padding_patch=padding_patch,
            head_type="flatten",
            individual=False,
        )
        self.head = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features) → 主干需要 (batch, n_vars, seq_len)
        z = x.permute(0, 2, 1)
        # 主干输出：(batch, n_vars, target_window=1)
        z = self.backbone(z)
        # 合并 target_window 维度，并跨通道投影为标量
        z = z.squeeze(-1)  # (batch, n_vars)
        return self.head(z).squeeze(-1)
