"""序列拟合失败后，已写入的检查点必须保留在磁盘上。

`_fit_sequence_population` 会将检查点暂存到 `.models.<uuid>.tmp`，待所有折都完成拟合后，再通过 `os.replace` 提升该目录。异常处理程序会对暂存目录调用 `rmtree`，因此运行若因 Python 层异常中止，就会删除此前写入的所有检查点，下次尝试时必须重新拟合全部 16 折。

这造成了相反的行为：`SIGKILL` 会跳过异常处理程序并留下孤立目录，因此未捕获的进程终止比已捕获的异常保留了更多数据。2026-09-13 的机器崩溃记录显示，孤立目录中有 7 个折的 139 个检查点。

此处固定验证两项性质；只有第二项成立，移除异常处理程序才是安全的：

- a failure leaves the staging tree, with the checkpoints written before it
- a staging tree is invisible to the warm path, which gates on `models/` and cannot
  mistake a partial fit for a complete one
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DEEP_LEARNING = REPO / "case_studies" / "utils" / "deep_learning.py"


def _stage_and_fail(train_dir: Path, folds_written: int) -> Path:
    """构造暂存和提升区块的形态：先写入检查点，再于提升前抛出异常。"""
    staging = train_dir / ".models.deadbeef.tmp"
    model_dir = train_dir / "models"
    try:
        for fold in range(folds_written):
            fold_dir = staging / "lstm_h64" / f"fold_{fold:02d}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "epoch_05.pt").write_bytes(b"weights")
        raise RuntimeError("the fit died at the next fold")
        os.replace(staging, model_dir)  # noqa: B012 - unreachable, mirrors the real order
    except RuntimeError:
        # What the handler used to do here: shutil.rmtree(staging, ignore_errors=True)
        pass
    return staging


def test_a_failed_fit_leaves_its_checkpoints(tmp_path: Path) -> None:
    staging = _stage_and_fail(tmp_path, folds_written=7)

    assert staging.exists(), "the staging tree is the only copy of the fitted state"
    assert len(list(staging.rglob("*.pt"))) == 7


def test_the_surviving_tree_cannot_be_mistaken_for_a_complete_fit(tmp_path: Path) -> None:
    """预热路径以 `models/` 为门控目录，只有提升操作会创建该目录。"""
    _stage_and_fail(tmp_path, folds_written=7)

    # `_fit_sequence_population` 中的 `reused_fitted_state = model_dir.exists()`。
    assert not (tmp_path / "models").exists()
    # 该目录可供恢复流程发现，但不会被上述门控路径访问。
    assert [p.name for p in tmp_path.glob(".models.*.tmp")] == [".models.deadbeef.tmp"]


def test_the_promote_refuses_to_clobber_a_complete_fit(tmp_path: Path) -> None:
    """说明保留暂存目录为何不会破坏已完成的运行。

    同一个训练哈希的两次尝试各自拥有独立目录；第二次调用 `os.replace` 时会抛出异常，而不是替换第一次已提升的 `models/`。
    """
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "epoch_05.pt").write_bytes(b"the complete fit")

    staging = _stage_and_fail(tmp_path, folds_written=2)
    with pytest.raises(OSError, match="not empty"):
        os.replace(staging, model_dir)

    assert (model_dir / "epoch_05.pt").read_bytes() == b"the complete fit"


def _staging_handler() -> ast.ExceptHandler:
    """`_fit_sequence_population` 中保护暂存拟合流程的 `except` 分支。"""
    tree = ast.parse(DEEP_LEARNING.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        calls = {
            n.func.attr
            for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        }
        if {"run_dl_cv", "replace"} <= calls or (
            "replace" in calls and "run_dl_cv" in _names(node)
        ):
            assert len(node.handlers) == 1
            return node.handlers[0]
    raise AssertionError("the staged-fit try/except is no longer recognisable")


def _names(node: ast.AST) -> set[str]:
    return {
        n.func.id
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def test_the_handler_deletes_nothing() -> None:
    """上述测试无法替代的回归保护。

    上述测试模拟该代码区块，而本测试会直接读取它。若重新加入 `rmtree` 或在异常处理程序中添加任何其他删除操作，中断的运行就又会导致整个拟合过程需要重做。
    """
    handler = _staging_handler()
    deleting = {"rmtree", "unlink", "rmdir", "remove"}
    called = {
        n.func.attr
        for n in ast.walk(handler)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    } | _names(handler)
    assert not (called & deleting), f"the staging tree is deleted again by {called & deleting}"
    # 必须继续抛出异常：若吞掉故障，就会登记一次从未完成拟合的运行。
    assert any(isinstance(n, ast.Raise) for n in ast.walk(handler))
