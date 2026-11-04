"""第 25 章异步 notebook 执行测试。"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
from pathlib import Path

CHAPTER_DIR = Path(__file__).parents[1] / "25_live_trading"
sys.path.insert(0, str(CHAPTER_DIR))

from async_utils import run_async  # noqa: E402


def test_run_async_without_running_loop() -> None:
    async def identify_loop() -> tuple[int, bool]:
        return threading.get_ident(), asyncio.get_running_loop().is_running()

    thread_id, loop_running = run_async(identify_loop())

    assert thread_id == threading.get_ident()
    assert loop_running is True


# 嵌套循环测试的主体在新解释器中运行。有关不能在当前解释器中运行的原因，参见
# `test_run_async_completes_inside_a_running_loop`。
_NESTED_LOOP_DRIVER = """
import asyncio, sys
sys.path.insert(0, {chapter_dir!r})
from async_utils import run_async


async def outer():
    assert asyncio.get_running_loop().is_running()

    async def inner():
        await asyncio.sleep(0)
        return "inner-done"

    depth = 0

    async def counted():
        nonlocal depth
        depth += 1
        return depth

    return run_async(counted()), run_async(inner())


depth, value = asyncio.run(outer())
print("DEPTH:", depth)
print("VALUE:", value)
"""


def test_run_async_completes_inside_a_running_loop() -> None:
    """该辅助函数要解决的情况：notebook 内核已经在运行事件循环。

    直接调用 ``asyncio.run`` 会在这种情况下抛出异常。``run_async`` 承诺的是可等待对象仍能运行至完成，并返回其结果；它不承诺使用哪个线程或事件循环，因为本章所带的 nest_asyncio 形式与每次调用创建线程的形式并不相同。

    将它放在子进程中运行并非为了整洁。本测试中的这条路径会调用 ``nest_asyncio.apply``，它修改的是解释器，而非传入的循环。根据 Python 3.14 上的测量，``asyncio.run`` 会被替换为
    ``nest_asyncio._patch_asyncio.<locals>.run`` 以及 ``asyncio.Task`` 会从 ``_asyncio.Task`` 替换为纯 Python 的 ``asyncio.tasks.Task``。这些修改都不会被撤销，因此同一进程中的后续测试都会继承它们。此后，任何通过 asyncio 驱动内核的代码都会因以下错误而失败：``RuntimeError:
    Timeout should be used inside a task``。曾在 papermill 的单单元格 notebook 上复现：它在干净解释器中会执行，在已运行过本测试的解释器中则会抛出该错误。

    允许这些修改泄漏的代价由本地运行 ``pytest tests/`` 的人承担：该文件的排序位置早于所有执行 notebook 的测试，会导致它们全部失败。CI 从未发现此问题，因为 ``test_case_studies.py`` 和 ``test_chapter_notebooks.py`` 被隔离在 ``test-unit`` 之外，并在各自的任务中单独运行。

    新解释器没有已被修改的 asyncio 可供继承；无论哪种运行方式，待测行为都相同：可等待对象完成运行并返回结果。如果将来把这段测试改回进程内运行，``test_the_module_leaves_asyncio_unpatched`` 会因此失败。
    """
    completed = subprocess.run(
        [sys.executable, "-c", _NESTED_LOOP_DRIVER.format(chapter_dir=str(CHAPTER_DIR))],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "DEPTH: 1" in completed.stdout, completed.stdout + completed.stderr
    assert "VALUE: inner-done" in completed.stdout, completed.stdout + completed.stderr


def test_run_async_propagates_the_exception_the_awaitable_raises() -> None:
    class Boom(Exception):
        pass

    async def explode() -> None:
        raise Boom("from inside the awaitable")

    try:
        run_async(explode())
    except Boom as exc:
        assert str(exc) == "from inside the awaitable"
    else:  # pragma: no cover - 辅助函数不得吞掉异常
        raise AssertionError("run_async swallowed the awaitable's exception")


def test_the_module_leaves_asyncio_unpatched() -> None:
    """本文件中的任何内容都不得修改解释器级 asyncio，以免影响本次运行的后续部分。

    该测试排在最后，观察前面测试留下的状态。它是子进程测试
    ``test_run_async_completes_inside_a_running_loop`` 的负向对照：若在当前进程运行其主体，本测试就会失败，并指出被替换的对象。

    ``nest_asyncio`` 实际重新绑定的就是这两个名称。``asyncio.run`` 会变成 ``nest_asyncio`` 中的闭包，``asyncio.Task`` 会从 C 加速器替换为纯 Python 类。后者会导致 ``asyncio.timeout`` 在 papermill 中抛出异常，因为它会将当前运行的任务与 C 类型进行比较。
    """
    assert asyncio.run.__module__ == "asyncio.runners", (
        f"asyncio.run is {asyncio.run.__module__}.{asyncio.run.__qualname__}, not "
        "asyncio.runners.run - something in this file applied nest_asyncio in-process "
        "and every notebook-executing test after it will fail"
    )
    assert asyncio.Task.__module__ == "_asyncio", (
        f"asyncio.Task is {asyncio.Task.__module__}.{asyncio.Task.__name__}, not the C "
        "_asyncio.Task - nest_asyncio replaced it in-process, and asyncio.timeout will "
        "then raise 'Timeout should be used inside a task' under papermill"
    )
