"""随机贴现因子网络（Chen、Pelger、Zhu，2024）。

对抗式架构：
- SDFNetwork：根据特征学习投资组合权重（可选宏观 LSTM）
- MomentNetwork：对抗网络学习工具投资组合，以揭示定价失败
- 三阶段训练：无条件预热 -> 对抗训练轮次

当 n_macro_features=0 时，不启用 LSTM 分支（案例研究中的用法）。
当 n_macro_features>0 时，由完整 LSTM 处理宏观指标（教学 Notebook 中的用法）。

参考文献：Chen、Pelger、Zhu（2024）"Deep Learning in Asset Pricing"
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SDFNetwork(nn.Module):
    """SDF 网络：根据资产特征和可选宏观状态学习投资组合权重。

    架构：
    - 可选 MacroLSTM 处理宏观特征，提取经济状态
    - FFN 组合资产特征（和可选宏观状态），生成个股权重
    - SDF = 1 + sum(weights * returns)

    参数：
        n_asset_features：资产特征数量
        n_macro_features：宏观特征数量（设为 0 可禁用 LSTM）
        state_dim：LSTM 隐藏状态维度
        hidden_dim：FFN 隐藏层大小
        dropout：Dropout 比例
    """

    def __init__(
        self,
        n_asset_features: int,
        n_macro_features: int = 0,
        state_dim: int = 4,
        hidden_dim: int = 64,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.use_macro = n_macro_features > 0

        if self.use_macro:
            # 按 CPZ 论文实现，dropout 仅用于 SDF 的 FFN——宏观 LSTM 接收原始输入。此前的实现曾在宏观分支加入
            # `nn.Dropout`，但已发表规格中没有这一设置；为与参考实现一致，现已移除。
            self.lstm = nn.LSTM(
                input_size=n_macro_features,
                hidden_size=state_dim,
                batch_first=True,
            )

        ffn_input_dim = n_asset_features + (state_dim if self.use_macro else 0)
        self.ffn = nn.Sequential(
            nn.Linear(ffn_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        asset_features: torch.Tensor,  # (T, N, F_asset)
        macro_features: torch.Tensor | None = None,  # (T, F_macro)
        mask: torch.Tensor | None = None,  # (T, N)
        h0: torch.Tensor | None = None,
        c0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
        """前向传播并生成 SDF 权重。

        返回：
            weights：(n_valid,)每个有效观测对应的权重
            (h_n, c_n)：LSTM 状态（未使用宏观特征时为 None）
        """
        if self.use_macro and macro_features is None:
            raise ValueError(
                "macro_features must be provided when n_macro_features > 0; "
                "the SDF LSTM branch has no fallback."
            )
        if (h0 is None) != (c0 is None):
            raise ValueError("h0 and c0 must be provided together (or both None).")

        T, N, F = asset_features.shape

        if mask is None:
            mask = torch.ones(T, N, dtype=torch.bool, device=asset_features.device)

        if self.use_macro and macro_features is not None:
            if h0 is None:
                h0 = torch.zeros(1, 1, self.state_dim, device=asset_features.device)
                c0 = torch.zeros(1, 1, self.state_dim, device=asset_features.device)

            macro_seq = macro_features.unsqueeze(0)  # (1, T, F_macro)
            macro_states, (h_n, c_n) = self.lstm(macro_seq, (h0, c0))
            macro_states = macro_states.squeeze(0)  # (T, state_dim)
            macro_tiled = macro_states.unsqueeze(1).expand(-1, N, -1)

            asset_flat = asset_features[mask]
            macro_flat = macro_tiled[mask]
            ffn_input = torch.cat([asset_flat, macro_flat], dim=1)
        else:
            asset_flat = asset_features[mask]
            ffn_input = asset_flat
            h_n = c_n = None

        weights = self.ffn(ffn_input).squeeze(-1)
        return weights, (h_n, c_n)


class MomentNetwork(nn.Module):
    """矩条件网络（对抗网络）：为对抗矩条件学习工具组合。

    寻找满足 E[M * R * Z] != 0 的测试资产组合，以揭示 SDF 定价失败。

    参数：
        n_asset_features：资产特征数量
        n_macro_features：宏观特征数量（设为 0 可禁用 LSTM）
        n_instruments：学习得到的工具数量
        state_dim：LSTM 隐藏状态维度
        dropout：Dropout 比例
    """

    def __init__(
        self,
        n_asset_features: int,
        n_macro_features: int = 0,
        n_instruments: int = 8,
        state_dim: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.n_instruments = n_instruments
        self.use_macro = n_macro_features > 0

        if self.use_macro:
            # 按 CPZ 论文实现，矩条件网络没有 FFN 隐藏层，也不对宏观输入执行 dropout；LSTM 接收原始输入。
            self.lstm = nn.LSTM(
                input_size=n_macro_features,
                hidden_size=state_dim,
                batch_first=True,
            )

        ffn_input_dim = n_asset_features + (state_dim if self.use_macro else 0)
        self.ffn = nn.Sequential(
            nn.Linear(ffn_input_dim, n_instruments),
            nn.Tanh(),
        )

    def forward(
        self,
        asset_features: torch.Tensor,  # (T, N, F_asset)
        macro_features: torch.Tensor | None = None,  # (T, F_macro)
        h0: torch.Tensor | None = None,
        c0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
        """前向传播并生成工具。

        返回：
            instruments：(n_instruments, T, N)
            (h_n, c_n)：LSTM 状态（未使用宏观特征时为 None）
        """
        if self.use_macro and macro_features is None:
            raise ValueError(
                "macro_features must be provided when n_macro_features > 0; "
                "the moment-network LSTM branch has no fallback."
            )
        if (h0 is None) != (c0 is None):
            raise ValueError("h0 and c0 must be provided together (or both None).")

        T, N, F = asset_features.shape

        if self.use_macro and macro_features is not None:
            if h0 is None:
                h0 = torch.zeros(1, 1, self.state_dim, device=asset_features.device)
                c0 = torch.zeros(1, 1, self.state_dim, device=asset_features.device)

            macro_seq = macro_features.unsqueeze(0)
            macro_states, (h_n, c_n) = self.lstm(macro_seq, (h0, c0))
            macro_states = macro_states.squeeze(0)
            macro_tiled = macro_states.unsqueeze(1).expand(-1, N, -1)

            ffn_input = torch.cat([asset_features, macro_tiled], dim=2)
        else:
            ffn_input = asset_features
            h_n = c_n = None

        instruments = self.ffn(ffn_input)  # (T, N, n_instruments)
        instruments = instruments.permute(2, 0, 1)  # (n_instruments, T, N)
        return instruments, (h_n, c_n)


# ---------------------------------------------------------------------------
# SDF 构造与损失函数
# ---------------------------------------------------------------------------


def get_segment_ids(mask: torch.Tensor) -> torch.Tensor:
    """创建分段 ID，将有效观测映射到时间步。

    参数：
        mask：(T, N)布尔掩码

    返回：
        segment_ids：(n_valid,)每个有效观测对应的时间步索引
    """
    T, N = mask.shape
    time_ids = torch.arange(T, device=mask.device).unsqueeze(1).expand(-1, N)
    return time_ids[mask]


def construct_sdf(weights: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """根据权重和收益构造 SDF。

    每个时间步的 SDF_t = 1 + sum_i(w_i * r_i)。

    参数：
        weights：(n_valid,)SDF 权重
        returns：(T, N)资产收益
        mask：(T, N)有效观测掩码

    返回：
        sdf：(T,)各时间步的 SDF 值
    """
    T, N = returns.shape
    returns_flat = returns[mask]
    segment_ids = get_segment_ids(mask)

    weighted_returns = weights * returns_flat
    sdf_values = torch.zeros(T, device=weights.device)
    sdf_values.scatter_add_(0, segment_ids, weighted_returns)

    return 1 + sdf_values


def unconditional_loss(
    weights: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor,
    n_obs_per_asset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """无条件定价损失：使用常数工具 Z=1，计算 E[M * R * 1]^2。

    返回：
        loss：标量 MSE
        sdf：(T,)
    """
    T, N = returns.shape
    mask_float = mask.float()

    sdf = construct_sdf(weights, returns, mask)
    sdf_expanded = sdf.unsqueeze(1)

    instruments = torch.ones(1, T, N, device=weights.device)
    sample_moments = returns * mask_float * sdf_expanded * instruments

    weighted_moments = sample_moments.sum(dim=1) / n_obs_per_asset.clamp(min=1)
    n_obs_norm = n_obs_per_asset / n_obs_per_asset.max()

    loss = (weighted_moments.pow(2) * n_obs_norm).mean()
    return loss, sdf


def conditional_loss(
    weights: torch.Tensor,
    instruments: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor,
    n_obs_per_asset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """条件定价损失：使用学习得到的工具，计算 E[M * R * Z]^2。

    参数：
        weights：(n_valid,)
        instruments：(n_instruments, T, N)
        returns：(T, N)
        mask：(T, N)
        n_obs_per_asset：(N,)

    返回：
        loss：标量 MSE
        sdf：(T,)
    """
    T, N = returns.shape
    n_instruments = instruments.shape[0]
    mask_float = mask.float()

    sdf = construct_sdf(weights, returns, mask)
    sdf_expanded = sdf.unsqueeze(1)

    sample_moments = returns * mask_float * sdf_expanded * instruments

    weighted_moments = sample_moments.sum(dim=1) / n_obs_per_asset.clamp(min=1)
    n_obs_norm = n_obs_per_asset / n_obs_per_asset.max()
    n_obs_tiled = n_obs_norm.unsqueeze(0).expand(n_instruments, -1)

    loss = (weighted_moments.pow(2) * n_obs_tiled).mean()
    return loss, sdf


def compute_sharpe(sdf: torch.Tensor) -> torch.Tensor:
    """SDF 投资组合(1 - M)的 Sharpe 比率。

    使用总体标准差（``unbiased=False``），确保各折之间的验证指标遵循固定约定。若 SDF 序列为空或为常数，则返回 0 而非 NaN，
    使训练器比较检查点时保持确定性。
    """
    portfolio_return = 1 - sdf
    if portfolio_return.numel() == 0:
        return torch.zeros((), device=sdf.device, dtype=sdf.dtype)
    mean = portfolio_return.mean()
    std = portfolio_return.std(unbiased=False).clamp(min=1e-8)
    out = mean / std
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))
