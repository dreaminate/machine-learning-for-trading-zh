"""对根据训练数据计算出的超参数进行舍入。

派生超参数——例如由设计矩阵计算的 Lasso alpha，或由标签标准差计算的 Huber delta——
会在末位带有浮点数计算路径造成的噪声。该噪声对拟合没有任何影响，却会使注册表为同一
配置生成两个训练身份：polars 和 pandas 折路径对同一配置分别得到
``0.004286799774493045`` 和 ``0.004286799774493049``，注册表因而为一个已声明模型
记录了两行。

舍入既发生在记录数值之前，*也发生在将数值传给估计器之前*，因此该身份始终描述实际拟合的模型。
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["DERIVED_PARAM_SIGNIFICANT_DIGITS", "quantize_derived"]

# 远细于拟合会响应的任何精度，同时又远粗于上述噪声。
DERIVED_PARAM_SIGNIFICANT_DIGITS = 12


def quantize_derived(value: Any) -> Any:
    """将根据数据计算的浮点数舍入到承载有效信息的位数。"""
    if not isinstance(value, float) or value == 0.0 or not math.isfinite(value):
        return value
    magnitude = math.floor(math.log10(abs(value)))
    return round(value, DERIVED_PARAM_SIGNIFICANT_DIGITS - 1 - magnitude)
