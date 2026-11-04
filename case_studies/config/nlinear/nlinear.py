"""NLinear：用于时间序列回归的 Normalization-Linear 基线。

该模型来自 Zeng 等人（2023）的论文 *Are Transformers Effective for Time Series Forecasting?*（AAAI 2023）。
名称中的 "N" 是字面含义：减去最后一个观测值，按通道沿时间轴应用线性映射，然后**加回最后一个观测值**。
若不加回，该模型就不是 NLinear，而只是带 dropout 正则化的线性回归器。

此文件是作者在 https://github.com/cure-lab/LTSF-Linear （Apache 2.0）中的参考实现，仅作少量适配：

- 论文中的 `forward` 面向预测任务，返回 `(batch, pred_len, channels)`。对于横截面标量回归，我们将 `pred_len=1`，
  并添加单个 `Linear(channels -> 1)` 投影头，将各通道压缩为一个标量。
- 保留作者的 `individual` 标志（按通道使用权重或共享权重），默认值为 False（共享权重——论文重点讨论的变体）。
- 在回归头之前应用反归一化（`x + seq_last`），以便回归头与真实目标使用相同尺度。

保留供工厂调用的接口：
  NLinear(lookback: int, n_features: int, dropout: float = 0.1)
  forward(x: (batch, seq_len, n_features)) -> (batch,)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class NLinear(nn.Module):
    """Normalization-Linear 基线（Zeng 等人，2023）。

    按通道处理：减去最后一个值；对每个通道分别（或共享）应用 Linear(seq_len -> 1)；加回最后一个值；
    然后通过 Linear(n_features -> 1) 投影为标量。
    """

    def __init__(
        self,
        lookback: int,
        n_features: int,
        dropout: float = 0.1,
        pred_len: int = 1,
        individual: bool = False,
    ):
        super().__init__()
        self.seq_len = lookback
        self.pred_len = pred_len
        self.channels = n_features
        self.individual = individual

        if individual:
            self.Linear = nn.ModuleList()
            for _ in range(n_features):
                self.Linear.append(nn.Linear(lookback, pred_len))
        else:
            self.Linear = nn.Linear(lookback, pred_len)

        self.dropout = nn.Dropout(dropout)
        # 标量回归头：(pred_len * n_features) -> 1。
        # pred_len=1 时，这等价于对各通道作线性聚合。
        self.head = nn.Linear(pred_len * n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x：(batch, seq_len, channels)——与论文采用的约定一致。
        seq_last = x[:, -1:, :].detach()
        x = x - seq_last

        if self.individual:
            output = torch.zeros(
                x.size(0), self.pred_len, x.size(2), dtype=x.dtype, device=x.device
            )
            for i in range(self.channels):
                output[:, :, i] = self.Linear[i](x[:, :, i])
            x = output
        else:
            # 调整维度顺序，使 Linear 对每个通道沿时间轴映射。
            x = self.Linear(x.permute(0, 2, 1)).permute(0, 2, 1)

        # 反归一化——这就是 NLinear 名称中的 "N"。
        x = x + seq_last  # (batch, pred_len, channels)

        # 标量回归头。
        x = self.dropout(x.reshape(x.size(0), -1))
        return self.head(x).squeeze(-1)
