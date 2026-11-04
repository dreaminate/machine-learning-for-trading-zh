"""在不存在 POSIX `resource` 模块的平台上，也必须能够导入 `case_studies.utils.runtime`。

每个模型 runner 都会导入它，因此直接 `import resource` 会导致原生 Windows 上的 `import case_studies.utils.gbm` 完全失败，报错为
`ModuleNotFoundError: No module named 'resource'`。econml 0.17.0 使 `uv sync` 能在该平台完成后，这个问题是在 Reader 安装遍历中发现的。

该模块提供的两项读数属于成本，而非结果：本模块声明这些读数都不能影响拟合结果，因此在不同平台上采用不同的成本测量方式，
不会改变读者获得的数值。
"""

from __future__ import annotations

import builtins
import importlib
import sys
import time

import pytest

MODULE = "case_studies.utils.runtime"


@pytest.fixture
def runtime_without_resource(monkeypatch):
    """在 `resource` 不存在的情况下导入模块，模拟 Windows 解释器看到的环境。"""
    real_import = builtins.__import__

    def _import(name, *args, **kwargs):
        if name == "resource":
            raise ModuleNotFoundError("No module named 'resource'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    monkeypatch.delitem(sys.modules, "resource", raising=False)
    module = importlib.import_module(MODULE)
    yield module
    # 将真实模块留给本会话中的其他测试使用。
    monkeypatch.undo()
    importlib.reload(importlib.import_module(MODULE))


def test_the_module_imports_without_the_posix_resource_module(runtime_without_resource):
    assert runtime_without_resource.resource is None


def test_cpu_seconds_still_reports_process_cpu_time(runtime_without_resource):
    """`time.process_time()` 累加该进程的用户态和系统态 CPU 时间，与 `ru_utime + ru_stime` 的含义相同。两次读数之差仍表示本次运行耗时。"""
    before = runtime_without_resource.cpu_seconds()
    deadline = time.process_time() + 0.02
    while time.process_time() < deadline:
        pass
    after = runtime_without_resource.cpu_seconds()

    assert before >= 0.0
    assert after > before


def test_resource_measurement_still_records_every_field(runtime_without_resource, monkeypatch):
    """在 Windows 上，`process_peak_rss_bytes` 通过 Windows 辅助函数读取；此处无法运行该辅助函数，因此用替身验证该字段仍会填充，
    且 `cores_used` 仍会计算得出。"""
    monkeypatch.setattr(runtime_without_resource, "_windows_peak_working_set", lambda: 4096)

    measured = runtime_without_resource.resource_measurement(elapsed_s=2.0, cpu_s=8.0)

    assert measured["process_peak_rss_bytes"] == 4096
    assert measured["cpu_s"] == 8.0
    assert measured["cores_used"] == 4.0
    assert measured["cpu_count"] == runtime_without_resource.os.cpu_count()


def test_the_posix_reading_is_unchanged_where_resource_exists():
    """当前运行平台仍提供 `getrusage`，因此记录的数值不会变化。"""
    runtime = importlib.import_module(MODULE)
    if runtime.resource is None:  # pragma: no cover - only on Windows
        pytest.skip("no POSIX resource module on this platform")
    assert runtime.peak_rss_bytes() > 0
    assert runtime.cpu_seconds() > 0.0
