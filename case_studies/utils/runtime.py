"""模型运行器的运行来源记录与资源测量。

本模块不属于任何模型族的源码身份计算范围：线性模型和 GBM 的已声明版本都不含本模块，表格
深度学习、序列模型、潜在因子和因果推断计算的源码文件摘要也都不含本模块。运行记录中关于
自身的信息必须可以修改而不触发模型族重新拟合，因此声明的来源信息和资源采集逻辑放在本模块，
而不是各运行器中；若将它们移入参与摘要计算的模块，今后每次改动都会导致重新拟合。

本模块中的任何内容都不得影响拟合结果。
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# resource 仅适用于 POSIX，而每个模型运行器都会导入本模块；因此，在原生 Windows 上，仅执行
# `import case_studies.utils.gbm` 就会直接失败。Reader 安装遍历在 econml 0.17.0 使 `uv sync`
# 能在 Windows 上完成后发现了这一点。resource 提供的两项读数在下方都有精确的 Windows 等价实现；
# 本模块不会影响拟合结果，因此测量成本的方式因平台而异，不会使结果不同。
try:
    import resource
except ModuleNotFoundError:  # pragma: no cover - Windows
    resource = None

__all__ = [
    "ResourceUsage",
    "capture_resources",
    "cpu_seconds",
    "peak_rss_bytes",
    "resource_measurement",
    "runtime_provenance",
    "source_commit",
    "worktree_marker",
]


def worktree_marker(repository_root: Any | None = None) -> str:
    """返回一个后缀，用来说明记录的提交是否对应实际工作树。

    提交标识的是已提交的内容，而不是实际执行的内容。若运行从带有未提交修改的工作树启动，记录所
    声明的源码就无法生成该运行结果，而记录行本身也没有说明这一点。三种状态，各自含义不同：

    * ``""``：工作树与该提交一致。
    * ``"+dirty"``：至少一个已跟踪文件不同，无论修改是否已暂存。
    * ``"+untracked"``：所有已跟踪文件均一致，但存在未跟踪文件。这是较轻的异常，但仍然是异常：
      未跟踪模块可以被导入，未跟踪产物也可以被读取。
    * ``"+unknown"``：git 无法给出状态，因此记录行也无法说明状态。

    ``ml4t/agents`` 中 ``scripts/nb-run.sh:1103`` 的 ``py_vs_head`` 使用相同的三个状态词，
    严重程度顺序也一致，因此读取登记行并将它与注册表行比较时，比较口径相同。

    只有此项改动落地后写入的运行记录才会带标记。历史记录未标记并不能说明当时的工作树干净；
    可供比较的工作树已经不存在，因此无法也不会回填。

    该标记回答的是一个更窄的问题：在另一个仓库中，某个笔记本配套的 .py 文件是否与 HEAD 一致；
    它不能表示本列记录的状态。
    """
    command = ["git", "--no-optional-locks"]
    if repository_root is not None:
        command += ["-C", str(repository_root)]
    command += ["status", "--porcelain"]
    try:
        status = subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "+unknown"
    lines = [line for line in status.splitlines() if line.strip()]
    if any(not line.startswith("??") for line in lines):
        return "+dirty"
    return "+untracked" if lines else ""


def source_commit(repository_root: Any) -> str:
    """返回运行所基于的提交，并附加工作树标记。

    若 git 完全无法查询，则返回 ``unknown``。后缀的含义，以及为何未标记的记录不能证明工作树
    干净，见 :func:`worktree_marker`。
    """
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return commit + worktree_marker(repository_root)


def runtime_provenance(
    repository_root: Any,
    *,
    entry_point: str,
    packages: dict[str, str],
    **extra: Any,
) -> dict[str, Any]:
    """返回写在每条训练记录旁的已声明来源信息。

    这是不可变的那一部分：记录运行做了什么，而不是运行耗费了多少。注册该行时只写入一次；再次
    注册时会逐字节比较，因此不得向其中加入测量值。
    """
    record = {
        "entry_point": entry_point,
        "packages": dict(packages),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": source_commit(repository_root),
    }
    record.update(extra)
    return record


class ResourceUsage(dict):
    """一次拟合的资源开销；在 :func:`capture_resources` 代码块退出时填充。"""

    @property
    def elapsed_s(self) -> float:
        return float(self.get("elapsed_s", 0.0))


def _windows_peak_working_set() -> int:
    """本进程的峰值工作集大小，单位为字节；这是 Windows 版的 `ru_maxrss` 读数。

    `PROCESS_MEMORY_COUNTERS` 依次包含 `cb`、`PageFaultCount`，以及八个 `SIZE_T` 字段，其中
    `PeakWorkingSetSize` 是第一个字段。该读数本身已经以字节为单位，因此不再换算。若失败时返回
    0 会造成虚假测量，因此此处不抛出异常；仅当 API 本身拒绝请求时，调用方才会看到 0。
    """
    import ctypes
    from ctypes import wintypes

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _Counters()
    counters.cb = ctypes.sizeof(_Counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    return int(counters.PeakWorkingSetSize) if ok else 0


def peak_rss_bytes() -> int:
    """本进程的常驻内存峰值，单位为字节。

    ``ru_maxrss`` 是进程生命周期内的历史最高值，不会下降，因此这里记录的是笔记本进程的峰值，
    而不是刚完成的那次运行的峰值。并发策略需要据此判断笔记本是否能与其他任务共用机器，因此
    字段名也明确表示了这一点。

    ``ru_maxrss`` 没有跨平台统一的单位：Linux 返回千字节，macOS 返回字节，因此单位换算系数须
    根据平台确定，不能预设为同一值。若在 macOS 上误按千字节换算，报告的峰值会放大 1024 倍；
    `scripts/pre_run_gate.py` 会将该数值以 GB 打印，供检查使用。
    """
    if resource is None:  # pragma: no cover - Windows
        return _windows_peak_working_set()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    scale = 1 if sys.platform == "darwin" else 1024
    return int(usage.ru_maxrss) * scale


def cpu_seconds() -> float:
    """截至当前本进程消耗的 CPU 时间；两次读数之差就是该次运行的 CPU 时间。"""
    if resource is None:  # pragma: no cover - Windows
        # 本进程的用户态与系统态 CPU 时间之和，即 ru_utime + ru_stime 的含义。
        return float(time.process_time())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def resource_measurement(
    *,
    elapsed_s: float,
    cpu_s: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """按注册表记录的格式返回已完成运行的资源开销。

    ``cores_used`` 是 CPU 秒数除以墙钟秒数，决定了有多少个笔记本可以共用机器。仅凭墙钟时间
    无法还原该数值：一个核心运行一小时和二十个核心运行一小时，在记录此项之前看起来完全相同。
    """
    measured: dict[str, Any] = {
        "elapsed_s": float(elapsed_s),
        "process_peak_rss_bytes": peak_rss_bytes(),
        "cpu_count": os.cpu_count(),
    }
    if cpu_s is not None:
        measured["cpu_s"] = float(cpu_s)
        measured["cores_used"] = (float(cpu_s) / elapsed_s) if elapsed_s > 0 else 0.0
    measured.update({key: value for key, value in extra.items() if value is not None})
    return measured


@contextmanager
def capture_resources(**declared: Any) -> Iterator[ResourceUsage]:
    """测量代码块运行期间的墙钟时间、CPU 时间和内存峰值。

    ``cpu_s / elapsed_s`` 表示代码块实际使用了多少个核心，决定两个笔记本能否同时运行。两项
    时间都不可少：仅看耗时无法判断运行是受 CPU 限制，还是大部分时间都在等待。
    """
    measured = ResourceUsage(declared)
    started_wall = time.perf_counter()
    started_cpu = cpu_seconds()
    try:
        yield measured
    finally:
        measured.update(
            resource_measurement(
                elapsed_s=time.perf_counter() - started_wall,
                cpu_s=cpu_seconds() - started_cpu,
            )
        )
