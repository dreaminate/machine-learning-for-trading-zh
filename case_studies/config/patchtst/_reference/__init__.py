"""随仓库附带的 PatchTST 参考实现。

来源：https://github.com/yuqinie98/PatchTST（MIT License）
RevIN 来源：https://github.com/ts-kim/RevIN（MIT License）

除以下修改外，代码均保留论文作者仓库中的原文：
  - 将导入路径改为此子包中的相对导入。
  - 未作功能性修改。

PatchTST 论文：
  Nie、Nguyen、Sinthong、Kalagnanam（2023），*A Time Series is Worth 64 Words:
  Long-term Forecasting with Transformers*，发表于 ICLR 2023。

RevIN 论文：
  Kim、Kim、Tae、Park、Choi、Choo（2022），*Reversible Instance Normalization
  for Accurate Time-Series Forecasting against Distribution Shift*，发表于 ICLR 2022。
"""

from case_studies.config.patchtst._reference.backbone import PatchTST_backbone

__all__ = ["PatchTST_backbone"]
