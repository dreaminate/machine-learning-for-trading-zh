"""用于端到端资产配置的 DeePM 风格深度组合管理。

本包实现了以下文献中的关键组件：
- Zhang、Zohren 与 Roberts（2020）：可微 Sharpe 比率优化
- Wood、Roberts 与 Zohren（2026）：状态稳健的 DeePM 组合管理

组件：
- configs：用于特征、模型和训练的 dataclass 配置
- features：价格 → 特征面板工程（波动率标准化收益、MACD、z 分数）
- graph：宏观图先验构建（邻接矩阵掩码注意力）
- dataset：用于训练和推断的窗口化 PyTorch 数据集
- losses：可微 Sharpe 比率与 SoftMin 稳健目标
- model：完整的 DeePM 策略网络（FiLM、V-VSN、LSTM、横截面注意力）
- train：包含提前停止的训练循环
- inference：用于回测的滚动窗口推断
"""

from __future__ import annotations

from . import configs, dataset, features, graph, inference, losses, model, train, utils

__all__ = [
    "configs",
    "dataset",
    "features",
    "graph",
    "inference",
    "losses",
    "model",
    "train",
    "utils",
]
