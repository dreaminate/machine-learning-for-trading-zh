#!/usr/bin/env python3
"""为需要在运行前读取案例研究 registry 的脚本定位这些 registry。

只提供一个函数，因为两个运行前检查器需要同一个答案，而且曾以同一种方式得到错误答案。

**本模块要消除的缺陷。**`scripts/check_supersedes_literals.py` 和
`scripts/check_input_artifact_vintage.py` 都曾默认使用硬编码路径
`~/ml4t/artifacts/case_studies`。这个路径原本是产物存储位置，直到 2026-09-24 的存储整合
将所有 registry 移至 `~/Dropbox/ml4t/case-studies/<cs>/` 并删除了原路径。此后两个脚本都未失败：
registry 缺失是一种合法状态——读者克隆的仓库本来就没有 registry，因为 `run_log/` 被 gitignore 忽略——
因此两者都会报告缺失并以状态码零退出。替代关系检查器为全部九个案例研究打印了
`no registry on disk`，最后以 `0 live generation(s) declared
nowhere` 结束；版本检查器则打印 `0 artifact/label pair(s)`。
三个星期的运行都由两个什么也看不到的检查器把关。

2026-10-19 测得的代价是：`us_equities_panel/08_tabular_dl` 用 13 小时 49 分钟拟合了 48 个折，
却在冻结时被拒绝，提示 `a changed candidate set named
'us-equities-fwd-ret-1d-tabular-dl-v1' must explicitly supersedes f30d95e1fe5d`。
指向实际存储位置后，替代关系检查器会指出该沿革及其对应的诊断沿革，并打印声明它们所需的启动参数。

**因此，根目录必须从实际存在的 registry 推导，绝不预先指定。**
`--case-study` 工作树会将 `case_studies/<cs>/run_log` 以符号链接连接到规范存储位置，
所以 Notebook 打开的目录与源文件旁的目录属于不同目录树。解析其中一个链接，
再取其祖父目录，无论存储位置迁往何处，都能找到它；硬编码路径不具备这一性质。
普通检出目录要么有真实的 `run_log`，要么没有；两种情况都返回 registry 应在的 `<repo>/case_studies`。

`scripts/artifact_audit.py` 对 `features`/`labels` 执行相同推导，定位的是产物目录树而非 registry，
并有自己的测试。它被有意保留在原处：它回答的问题不同，而且在本函数返回可供报告的路径时会返回 `None`。
"""

from __future__ import annotations

from pathlib import Path


def registry_store_root(repo_root: Path) -> Path:
    """通过检出目录解析出包含 `<case study>/run_log/registry.db` 的目录树。"""
    case_studies = repo_root / "case_studies"
    linked = next(iter(sorted(case_studies.glob("*/run_log"))), None)
    # <root>/<case study>/run_log
    return linked.resolve().parents[1] if linked is not None else case_studies
