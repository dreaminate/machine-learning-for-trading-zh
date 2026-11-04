#!/usr/bin/env python3
"""若模块先加载 scikit-learn，后加载梯度提升库，则检查失败。

    python .github/scripts/check_openmp_import_order.py

scikit-learn、LightGBM、XGBoost、CatBoost 和 torch 各自附带 OpenMP 运行时，
最先加载的一个会控制整个进程。在 macOS ARM64 上，若读者先加载 scikit-learn 的 `libomp`，
再让 LightGBM 用多个线程拟合，内核就会因 `__kmp_suspend_initialize_thread` 内部的段错误而崩溃，
没有 Python 回溯，只有终止的内核。这曾耗费一名学生大半天时间（见 R2P 议题 #7 和 #10），
却无法在任何 Linux 运行器上复现，因此 CI 完全没有发现。

恢复顺序很容易，再次破坏它也同样容易：审查中难以看出，编辑器的“整理导入”还会撤销这种顺序。
因此需要本检查。

比较的两侧都不能仅按表面名称识别。`ml4t.diagnostic` 和 `shap` 会间接加载 scikit-learn，
因此即使模块只通过 `from ml4t.diagnostic.metrics import ...` 接触 scikit-learn，
也有相同缺陷，且调用处看不出来。另一方面，`case_studies.utils.gbm` 和
`case_studies.utils.model_analysis` 在模块级导入 lightgbm，因此可代表它。
本检查的第一版只关注 `sklearn` 和 `lightgbm` 名称，放过了十一个受影响模块，
其中包括每个案例研究 GBM 阶段都会导入的 `case_studies/utils/gbm.py`。
参见下方 BLAS_OMP 和 GBM_VIA。

延迟导入也无济于事：函数内部的 `import lightgbm` 执行时，模块顶部早已加载了 scikit-learn。
因此，即使模块级代码不使用该名称，修复仍需在模块级导入。

本检查读取每个 Notebook 配对的 `.py`，通过其自身源码覆盖 Notebook，而非解析 JSON。
在 isort 中，`import` 语句排在 `from ... import` 之前，因此通常的修复是
将两个导入块合并为一个规范导入块，而非添加 `# noqa`，或手工指定会与自动格式化器冲突的顺序。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# 自带 OpenMP 运行时且必须先初始化的库。
GBM = {"lightgbm", "xgboost", "catboost"}

# 在模块级导入上述某个库、因而可代表它的仓库模块。两者都是实际运行路径上的共享辅助模块：
# 每个案例研究的 GBM 阶段都会导入 `case_studies.utils.
# gbm`，所以 Notebook 即使未在任何地方写出 GBM 库名，也可能受影响。
# 此处应与两者各自未被直接使用的模块级 lightgbm 导入保持一致；
# 这些导入正是为此而保留，并标记了 F401 抑制。
GBM_VIA = ("case_studies.utils.gbm", "case_studies.utils.model_analysis")

# 会加载 scikit-learn 的 OpenMP 运行时、因而不能排在最前面的导入。
# `sklearn` 显然属于此类；另外两个会间接导入它，调用处看不出这一点，
# 也是本检查第一版漏掉的情况。此清单来自实测，而非猜测：
# 在全新解释器中导入候选包，并检查是否出现 OpenMP 运行时，即可重新推导：
#
#     python -c "import <pkg>, re; \
#         print([l for l in open('/proc/self/maps') if re.search(r'lib(omp|gomp|iomp5)', l)])"
#
# 以相同方式检查过 `econml`、`optuna`、`scipy` 和 `statsmodels`，
# 它们在导入时都不加载 OpenMP 运行时，因此有意未列入。
BLAS_OMP = ("sklearn", "ml4t.diagnostic", "shap")

SKIP_PARTS = {".venv", ".git", ".ipynb_checkpoints", "_reference", "node_modules"}

# 受影响，且被导入顺序之外的其他问题阻塞的条目。
#
# 每项列出一个仅靠重排导入无法消除的阻塞：Notebook 无法在完整环境中执行，
# 或重新执行本身是一项独立的内容决定，而非修复导入的附带步骤。
# 想避免重运行不算阻塞；只带有这一理由的条目应直接修复。
#
# 每次运行都会打印所有条目；已不再违规却仍列于此处的条目会使检查失败，
# 因此此清单不能成为悄悄搁置问题的地方。
#
# 发布时没有配对 `.py` 的副本不受这些限制影响：
# 编辑其中的导入单元格即可修复崩溃，并保留全部输出。
#
# 修订于 2026-08-08。
KNOWN_BLOCKED = {
    "11_ml_pipeline/07_case_study_insights.py": (
        "does not execute at all today: it calls insight_chapter.plot_rolling_daily_ic with a "
        "selected_prediction_hashes= argument that function has never accepted (line 678, "
        "TypeError). Predates this gate; reads registries and fits nothing, so it cannot crash"
    ),
    "12_gradient_boosting/02_gbm_comparison.py": (
        "its narrative quotes the library timings and speedup ratios it prints, so re-executing "
        "it is a content decision and not a side effect of this fix; fits a GBM, so it can "
        "still crash"
    ),
    "12_gradient_boosting/12_case_study_insights.py": (
        "pins an approved etfs registry SHA-256 that the local registry no longer matches, "
        "so it cannot be executed here; reads registries and fits nothing, so it cannot crash"
    ),
}


def first_import_lines(path: Path) -> tuple[dict[str, int], dict[str, int]]:
    """首次导入 GBM 与首次触发 scikit-learn 加载的导入所在行。"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return {}, {}

    gbm: dict[str, int] = {}
    omp: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            if name.split(".")[0] in GBM:
                gbm.setdefault(name.split(".")[0], node.lineno)
            for pkg in GBM_VIA:
                if name == pkg or name.startswith(pkg + "."):
                    gbm.setdefault(pkg, node.lineno)
            for pkg in BLAS_OMP:
                if name == pkg or name.startswith(pkg + "."):
                    omp.setdefault(pkg, node.lineno)
    return gbm, omp


def main() -> int:
    offenders: list[tuple[str, str, int, str, int]] = []
    blocked: list[tuple[str, str, int, str, int]] = []
    checked = 0

    for path in sorted(REPO.rglob("*.py")):
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        gbm, omp = first_import_lines(path)
        if not gbm or not omp:
            continue
        checked += 1
        first_gbm_pkg, first_gbm_line = min(gbm.items(), key=lambda kv: kv[1])
        first_omp_pkg, first_omp_line = min(omp.items(), key=lambda kv: kv[1])
        if first_omp_line >= first_gbm_line:
            continue
        rel = str(path.relative_to(REPO))
        row = (rel, first_omp_pkg, first_omp_line, first_gbm_pkg, first_gbm_line)
        (blocked if rel in KNOWN_BLOCKED else offenders).append(row)

    # 已列入清单但随后修复的文件不应继续保留在清单中：
    # 过时条目会使检查悄悄失去对某项内容的覆盖。
    still_bad = {row[0] for row in blocked}
    resolved = sorted(set(KNOWN_BLOCKED) - still_bad)

    if blocked:
        print("Known-blocked, reported but not failing:\n")
        for rel, omp_pkg, omp_line, gbm_pkg, gbm_line in blocked:
            print(f"  {rel}")
            print(f"    {omp_pkg} at line {omp_line}, before {gbm_pkg} at line {gbm_line}")
            print(f"    blocked: {KNOWN_BLOCKED[rel]}")
        print()

    if resolved:
        print(
            "These are in KNOWN_BLOCKED but no longer offend. Fix the import order's\n"
            "record by deleting their entries in this file:\n"
            + "".join(f"  {rel}\n" for rel in resolved)
        )
        return 1

    if offenders:
        print("OpenMP import order (macOS ARM64 kernel death):\n")
        for rel, omp_pkg, omp_line, gbm_pkg, gbm_line in offenders:
            print(f"  {rel}")
            print(f"    {omp_pkg} imported at line {omp_line}, before {gbm_pkg} at line {gbm_line}")
        print(
            f"\n{len(offenders)} of {checked} module(s) that use both.\n"
            "Move the GBM import above the one named on the left. Merging the two import\n"
            "blocks into a single isort-canonical block is usually enough, because plain\n"
            "`import x` sorts ahead of `from x import y`; check with\n"
            "`ruff check --select I --diff <file>` that the order is stable.\n"
            "If the GBM is only used inside a function, add a module-level\n"
            "`import lightgbm  # noqa: F401` anyway - a deferred import runs too late."
        )
        return 1

    print(
        f"OpenMP import order ok ({checked} modules import both a GBM and scikit-learn"
        f"; {len(blocked)} known-blocked)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
