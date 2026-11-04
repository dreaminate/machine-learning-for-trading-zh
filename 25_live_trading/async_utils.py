"""在 Notebook 内核中运行异步演示的辅助函数。"""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Awaitable

import nest_asyncio


def run_async[T](awaitable: Awaitable[T]) -> T:
    """在脚本和 Notebook 内核中运行可等待对象。"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    # nest_asyncio.apply 会调用一个在 3.14 中弃用的 asyncio 访问器。过滤器应放在这里，而不是各个 Notebook 中：
    # 调用时必须启用该过滤器；在某个单元中安装过滤器，无法保证执行到调用单元时仍然有效。过滤范围仅限这条消息。
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=r".*get_event_loop_policy.*",
        )
        nest_asyncio.apply(loop)
    return loop.run_until_complete(awaitable)
