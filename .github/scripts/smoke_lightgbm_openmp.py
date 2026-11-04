#!/usr/bin/env python3
"""在真实模块加载之后，沿真实导入路径执行多线程 LightGBM 拟合。

    python .github/scripts/smoke_lightgbm_openmp.py

`check_openmp_import_order.py` 读取源代码，因此其有效性取决于所列出的、会加载 scikit-learn 的导入。
本脚本则实际运行：先导入每个案例研究 GBM 阶段都会导入的 `case_studies.utils.gbm`，
它会加载 `ml4t.diagnostic`，进而加载 scikit-learn，然后让 LightGBM 使用多个线程拟合。
这正是曾使读者在 macOS ARM64 上的内核崩溃的顺序（R2P 议题 #7 和 #10）。

在 macOS ARM64 运行器上，此问题复发会造成段错误，使步骤失败却没有说明。
因此检查不依赖崩溃：它记录哪个自带 OpenMP 的库先被导入，若 scikit-learn 先加载，
就给出可读错误信息并判定失败。在 Linux 上这一判定也正确，尽管拟合本身不会崩溃；
这也正是此类缺陷曾在 CI 通过的情况下到达读者的原因。
"""

from __future__ import annotations

import importlib
import importlib.abc
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

OWNS_OPENMP = ("lightgbm", "xgboost", "catboost", "sklearn")

_order: list[str] = []


class _Recorder(importlib.abc.MetaPathFinder):
    """记录自带 OpenMP 的包首次导入的顺序。"""

    def find_spec(self, fullname, path=None, target=None):  # noqa: D102, ANN001
        top = fullname.split(".")[0]
        if top in OWNS_OPENMP and top not in _order:
            _order.append(top)
        return None  # 从不接管导入，只观察它


def main() -> int:
    sys.meta_path.insert(0, _Recorder())
    sys.path.insert(0, str(REPO))

    # 实际生产使用的导入路径，而非人为构造的路径。
    importlib.import_module("case_studies.utils.gbm")

    if not _order:
        print("no OpenMP-owning library was imported - the check is not exercising anything")
        return 1

    first = _order[0]
    if first == "sklearn":
        print(
            "scikit-learn's OpenMP runtime was initialized first "
            f"(import order: {_order}).\n"
            "On macOS ARM64 the next multithreaded LightGBM fit segfaults in\n"
            "__kmp_suspend_initialize_thread and takes the kernel with it. Import\n"
            "lightgbm above whatever brought scikit-learn up; run\n"
            ".github/scripts/check_openmp_import_order.py to find the file."
        )
        return 1

    # 有意使用多线程：单线程路径不会触及会崩溃的挂起/恢复机制。
    import lightgbm as lgb
    import numpy as np

    rng = np.random.default_rng(0)
    X = rng.standard_normal((512, 8))
    y = rng.standard_normal(512)
    lgb.LGBMRegressor(n_estimators=20, n_jobs=4, verbose=-1).fit(X, y)

    print(
        f"OpenMP runtime ok: {first} initialized first (import order: {_order}); "
        "4-thread LightGBM fit completed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
