"""登记的训练记录必须说明运行时使用了多少计算资源。

若记录中没有 `cores_used`，`pre_run_gate.py` 就无法通过“运行记录报告了使用了多少计算资源”检查。只有在 `elapsed_s` 之外还传入 `cpu_s` 时，记录中才会出现 `cores_used`（`utils/runtime.py:122-124`）。仅凭墙钟时间无法推算核心数：单核运行一小时与二十核运行一小时无法区分。

三个适配器只记录了 `elapsed_s`，没有记录 `cpu_s`；因此 tabular_dl、deep_learning 和 latent_factors 的记录无法通过该检查，而 linear 和 gbm 的记录始终可以。

本模块测试这一约定，且仅导入标准库实现的 `utils.runtime`，因此可在不依赖 torch 的 `test-unit` 作业中运行。TabM 辅助函数自身的测试需要导入 `tabular_dl`，也就需要 torch，因此放在该适配器其他测试所在的 `test_tabular_dl_runtime.py` 中。
"""

from __future__ import annotations

import pytest

from case_studies.utils.runtime import resource_measurement


def test_cores_used_needs_cpu_seconds():
    """明确规定检查门槛所需的输入，而不依赖隐含假设。"""
    assert "cores_used" not in resource_measurement(elapsed_s=10.0)
    measured = resource_measurement(elapsed_s=10.0, cpu_s=40.0)
    assert measured["cores_used"] == pytest.approx(4.0)


def test_a_zero_length_run_reports_no_cores_rather_than_dividing():
    measured = resource_measurement(elapsed_s=0.0, cpu_s=5.0)
    assert measured["cores_used"] == 0.0
