"""Lightning 每个 trainer 输出的横幅信息不得进入已执行的笔记本。

A checkpointed Darts 运行会为每个检查点间隔构建一个 Lightning trainer；每个 trainer 都会报告加速器、TPU 数量、可见 CUDA 设备、日志服务广告，以及 `fit` 停止的原因。若有 8 个折、100 个 epoch 且每 5 个 epoch 设一个检查点，就会产生 160 条报告，并作为输出条目插入笔记本的结果之间。

`_trainer_kwargs` 已关闭进度条和实验日志记录器。这些报告是 Lightning 自身日志记录器发出的 `rank_zero_info` 消息，这两项设置都无法拦截，因此报告仍然会出现。`tests/test_notebook_output_volume.py` 限制其造成的影响；本测试则固定检查问题原因。

本测试实际调用 `logging`，而不是读取日志级别；因为起作用的是最终生效的级别——父日志记录器上的 handler 仍会输出子日志记录器传递上来的消息。若仅断言 `getLevel()`，即使配置仍会打印消息，也可能通过。
"""

from __future__ import annotations

import logging

import pytest

from case_studies.utils.darts_forecasting import (
    _LIGHTNING_ANNOUNCEMENT_LOGGERS,
    _trainer_kwargs,
    silence_lightning_announcements,
)


@pytest.fixture(autouse=True)
def _restore_levels():
    saved = {name: logging.getLogger(name).level for name in _LIGHTNING_ANNOUNCEMENT_LOGGERS}
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


@pytest.mark.parametrize("name", _LIGHTNING_ANNOUNCEMENT_LOGGERS)
def test_an_announcement_is_dropped(name: str, caplog: pytest.LogCaptureFixture) -> None:
    logging.getLogger(name).setLevel(logging.INFO)
    silence_lightning_announcements()
    with caplog.at_level(logging.DEBUG):
        logging.getLogger(name).info("GPU available: True (cuda), used: True")
    assert not caplog.records


@pytest.mark.parametrize("name", _LIGHTNING_ANNOUNCEMENT_LOGGERS)
def test_a_real_warning_still_gets_through(name: str, caplog: pytest.LogCaptureFixture) -> None:
    """屏蔽横幅信息时，仍须保留 Lightning 的错误警告。"""
    silence_lightning_announcements()
    with caplog.at_level(logging.DEBUG):
        logging.getLogger(name).warning("checkpoint directory is not empty")
    assert [record.getMessage() for record in caplog.records] == [
        "checkpoint directory is not empty"
    ]


def test_building_trainer_kwargs_silences_them() -> None:
    """抑制设置随 trainer 配置一并生效，无需再单独调用一次。

    本模块中的每个 Darts 入口都会经过 `_trainer_kwargs`，因此调用方不会遗漏横幅抑制设置。
    """
    for name in _LIGHTNING_ANNOUNCEMENT_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)

    kwargs = _trainer_kwargs("cpu")

    assert kwargs["enable_model_summary"] is False
    assert all(
        logging.getLogger(name).level == logging.WARNING for name in _LIGHTNING_ANNOUNCEMENT_LOGGERS
    )
