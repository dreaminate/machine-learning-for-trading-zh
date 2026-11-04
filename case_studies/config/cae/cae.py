"""用于资产定价的条件自编码器（GKX 2021）。

架构：
- BetaNetwork：特征 -> 个股因子载荷
- FactorNetwork：管理型投资组合收益 -> 因子收益
- ConditionalAutoencoder：预测收益 = dot(betas, factors)

参考文献：Gu、Kelly、Xiu（2021）"Autoencoder Asset Pricing Models"
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BetaNetwork(nn.Module):
    """将股票特征映射为个股因子载荷。"""

    def __init__(self, n_characteristics: int, n_factors: int, hidden_units: tuple = (32,)):
        super().__init__()

        layers: list[nn.Module] = []
        in_features = n_characteristics

        for units in hidden_units:
            layers.append(nn.Linear(in_features, units))
            layers.append(nn.ReLU())
            in_features = units

        layers.append(nn.Linear(in_features, n_factors))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class FactorNetwork(nn.Module):
    """将管理型投资组合收益映射为因子收益（线性映射，无激活函数）。"""

    def __init__(self, n_instruments: int, n_factors: int):
        super().__init__()
        self.linear = nn.Linear(n_instruments, n_factors, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ConditionalAutoencoder(nn.Module):
    """用于资产定价的条件自编码器（GKX 架构）。

    架构：
    - Beta Network：特征 -> ReLU -> 因子载荷（使用 L1 正则化）
    - Factor Network：管理型投资组合 -> 因子收益（线性映射）
    - 输出：betas 与 factors 的点积

    参数：
        n_characteristics：股票特征数量(L)
        n_instruments：管理型投资组合工具数量（通常为 L+1）
        n_factors：潜在因子数量(K)
        hidden_units：BetaNetwork 隐藏层规模的元组
    """

    def __init__(
        self,
        n_characteristics: int,
        n_instruments: int,
        n_factors: int = 6,
        hidden_units: tuple = (32,),
    ):
        super().__init__()

        self.n_factors = n_factors
        self.n_characteristics = n_characteristics
        self.n_instruments = n_instruments

        self.beta_net = BetaNetwork(n_characteristics, n_factors, hidden_units)
        self.factor_net = FactorNetwork(n_instruments, n_factors)

    def forward(self, characteristics: torch.Tensor, portfolios: torch.Tensor) -> torch.Tensor:
        """前向传播。

        参数：
            characteristics：(batch_size, n_characteristics)个股特征
            portfolios：(batch_size, n_instruments)管理型投资组合特征

        返回：
            predicted_returns：(batch_size,)预测收益
        """
        betas = self.beta_net(characteristics)  # (batch, n_factors)
        factors = self.factor_net(portfolios)  # (batch, n_factors)
        pred = (betas * factors).sum(dim=1)
        return pred

    def get_betas(self, characteristics: torch.Tensor) -> torch.Tensor:
        """提取因子载荷。"""
        return self.beta_net(characteristics)

    def get_factors(self, portfolios: torch.Tensor) -> torch.Tensor:
        """提取因子收益。"""
        return self.factor_net(portfolios)


def l1_regularization(model: ConditionalAutoencoder, lambda_l1: float) -> torch.Tensor:
    """仅对 BetaNetwork 隐藏 Dense 层的权重应用 L1 正则化。

    与 GKX（2021）参考实现一致，只有*隐藏* Dense 层使用 ``kernel_regularizer='L1'``。
    偏置项不参与正则化（稀疏性对偏置没有实际意义），最终输出层 ``Linear(in, n_factors)`` 也不参与（外部正则化不应将因子载荷
    推向零——载荷大小由自编码器自身学习）。
    """
    layers = [m for m in model.beta_net.network if isinstance(m, nn.Linear)]
    if len(layers) <= 1:
        # 无隐藏层（CA0——直接线性投影）；无需应用 L1 正则化。
        return torch.zeros((), device=next(model.parameters()).device)
    hidden_layers = layers[:-1]  # 排除最终输出 Linear 层
    l1 = sum(layer.weight.abs().sum() for layer in hidden_layers)
    return lambda_l1 * l1
