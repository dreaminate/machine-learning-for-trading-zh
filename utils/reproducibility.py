"""通过一次调用初始化随机种子，保证 notebook 运行可复现。

任何会产生随机输出的 notebook 都应在前置代码中、import 之后且首次计算之前调用
``set_global_seeds()``。即便 Monte Carlo 演示有意保留不同运行间的变化，也应调用
该函数，并在 parameters cell 中声明 seed，便于读者显式修改。
"""

from __future__ import annotations

import os
import random


def set_global_seeds(seed: int = 42) -> None:
    """设置 Python ``random``、NumPy、Torch（CPU 与 CUDA）及 ``PYTHONHASHSEED``。

    Polars 与 pandas 中需要随机种子的操作在每次调用时接收 seed，例如
    ``df.sample(seed=seed)``；Polars 没有可设置的全局 seed。Scikit-learn estimator
    则逐实例接收 ``random_state=``。

    函数返回 None 而非 seed，避免 notebook 前置代码中的
    ``set_global_seeds(SEED)`` 额外渲染一个无意义的 ``42`` execute_result。
    若要向读者显示 seed，应显式调用 ``print(SEED)``。

    ``PYTHONHASHSEED`` 写入 ``os.environ``，只影响此后启动的子进程；它不会改变
    当前解释器的 hash 随机化，因为该值只在启动时读取。若要实现端到端 hash
    确定性，必须在启动 kernel 前设置环境变量 ``PYTHONHASHSEED=<seed>``。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
