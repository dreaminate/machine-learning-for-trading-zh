"""监督式自编码器（Jane Street 架构）。

三头网络：
1. Decoder：重建输入特征（正则化）
2. Aux Head：从瓶颈层预测（促使嵌入具备预测能力）
3. Main Head：带跳跃连接的完整 MLP（预测效果最佳）

包含 BatchNorm、Swish 激活、GaussianNoise 和跳跃连接。
分类输出（sigmoid）和回归输出（linear）均支持。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Swish(nn.Module):
    """Swish 激活：x * sigmoid(x)。

    也称 SiLU。为便于教学，直接显式实现。
    相较 ReLU 的优点：平滑、非单调、自门控，且不会产生死神经元。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class GaussianNoise(nn.Module):
    """训练期间添加的高斯噪声（dropout 的替代方式）。

    与 dropout 的乘性处理不同，此处添加连续噪声。
    对于希望引入不确定性、而非将连续特征置零的情况，这种方式更合适。

    参数：
        std：所加噪声的标准差
    """

    def __init__(self, std: float = 0.1):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x


class SupervisedAutoencoder(nn.Module):
    """Jane Street 监督式自编码器 MLP。

    三头架构：
    1. Decoder：重建输入特征（正则化）
    2. Aux Head：从瓶颈层预测（促使嵌入具备预测能力）
    3. Main Head：带跳跃连接的完整 MLP（预测效果最佳）

    参数：
        n_features：输入特征数量
        n_labels：输出标签数量
        hidden_units：各隐藏层大小 [encoder, decoder_mlp, mlp1, mlp2, ...]
        dropout_rates：各位置的 dropout 比例
        noise_std：输入噪声的标准差
        output_activation：分类使用 "sigmoid"，回归使用 "linear"
    """

    # Keras 的 `BatchNormalization()` 默认使用 eps=1e-3、momentum=0.99 来更新运行统计量。PyTorch 的惯例相反：
    # `momentum` 表示新批次的权重，因此与 Keras 等效的数值是 1 - 0.99 = 0.01。使用 PyTorch 默认值（eps=1e-5、momentum=0.1）
    # 会使每轮训练中评估时的统计量严重偏向最后看到的横截面，从而在金融面板上产生时间顺序漂移。
    BN_EPS = 1e-3
    BN_MOMENTUM = 0.01

    def __init__(
        self,
        n_features: int,
        n_labels: int = 1,
        hidden_units: list[int] | None = None,
        dropout_rates: list[float] | None = None,
        noise_std: float = 0.035,
        output_activation: str = "sigmoid",
    ):
        super().__init__()

        if hidden_units is None:
            hidden_units = [96, 96, 896, 448, 448, 256]
        if dropout_rates is None:
            dropout_rates = [0.035, 0.038, 0.424, 0.104, 0.492, 0.320, 0.272, 0.438]

        if len(hidden_units) != 6:
            raise ValueError(
                f"hidden_units must contain exactly 6 entries (encoder, aux_hidden, "
                f"main_mlp_1..4); got {len(hidden_units)}"
            )
        if len(dropout_rates) != 8:
            raise ValueError(
                f"dropout_rates must contain exactly 8 entries (noise, decoder, aux, "
                f"main_input, main_1..4); got {len(dropout_rates)}"
            )
        if output_activation not in {"sigmoid", "linear", "identity"}:
            raise ValueError(
                f"output_activation must be 'sigmoid' / 'linear' / 'identity'; "
                f"got {output_activation!r}"
            )

        self.n_features = n_features
        self.n_labels = n_labels
        self.output_activation = output_activation

        bn_eps = self.BN_EPS
        bn_mom = self.BN_MOMENTUM

        # 编码器：输入 -> 瓶颈层
        self.input_bn = nn.BatchNorm1d(n_features, eps=bn_eps, momentum=bn_mom)
        self.input_noise = GaussianNoise(noise_std)
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_units[0]),
            nn.BatchNorm1d(hidden_units[0], eps=bn_eps, momentum=bn_mom),
            Swish(),
        )

        # 解码器：从瓶颈层重建输入
        self.decoder_dropout = nn.Dropout(dropout_rates[1])
        self.decoder = nn.Linear(hidden_units[0], n_features)

        # 辅助头：根据解码器输出进行预测
        def _make_output_act() -> nn.Module:
            return nn.Sigmoid() if output_activation == "sigmoid" else nn.Identity()

        self.aux_head = nn.Sequential(
            nn.Linear(n_features, hidden_units[1]),
            nn.BatchNorm1d(hidden_units[1], eps=bn_eps, momentum=bn_mom),
            Swish(),
            nn.Dropout(dropout_rates[2]),
            nn.Linear(hidden_units[1], n_labels),
            _make_output_act(),
        )

        # 带跳跃连接的主 MLP 头
        concat_dim = n_features + hidden_units[0]
        self.main_bn = nn.BatchNorm1d(concat_dim, eps=bn_eps, momentum=bn_mom)
        self.main_dropout_input = nn.Dropout(dropout_rates[3])

        mlp_layers: list[nn.Module] = []
        in_dim = concat_dim
        for i, out_dim in enumerate(hidden_units[2:]):
            mlp_layers.extend(
                [
                    nn.Linear(in_dim, out_dim),
                    nn.BatchNorm1d(out_dim, eps=bn_eps, momentum=bn_mom),
                    Swish(),
                    nn.Dropout(dropout_rates[min(i + 4, len(dropout_rates) - 1)]),
                ]
            )
            in_dim = out_dim

        self.main_mlp = nn.Sequential(*mlp_layers)
        self.main_output = nn.Sequential(
            nn.Linear(in_dim, n_labels),
            _make_output_act(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播并返回全部三个输出。

        返回：
            decoded：重建的特征（用于 MSE 损失）
            aux_pred：辅助预测
            main_pred：主预测（效果最佳）
        """
        x_norm = self.input_bn(x)
        x_noisy = self.input_noise(x_norm)

        encoded = self.encoder(x_noisy)

        decoded = self.decoder(self.decoder_dropout(encoded))
        aux_pred = self.aux_head(decoded)

        concat = torch.cat([x_norm, encoded], dim=1)
        concat = self.main_bn(concat)
        concat = self.main_dropout_input(concat)
        mlp_out = self.main_mlp(concat)
        main_pred = self.main_output(mlp_out)

        return decoded, aux_pred, main_pred

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """仅返回主预测（用于推理）。

        强制切换到 ``eval`` 模式，确保即使调用方忘记退出训练模式，dropout、高斯噪声和 BatchNorm 批次统计量也不会影响预测。
        返回时恢复模型原有模式。
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                _, _, main_pred = self.forward(x)
            return main_pred
        finally:
            self.train(was_training)
