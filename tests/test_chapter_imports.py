"""防回归检查：各章辅助模块必须可从仓库根目录导入。

章节目录带数字前缀（如 ``25_live_trading``），因此不是 Python package；其中的
``async_utils`` 等辅助模块只有在章节目录进入 ``sys.path`` 后才能导入。
``sitecustomize.py`` 在 pyproject 中声明为顶层 py-module，并在各环境的解释器启动时
设置路径。本测试固定该契约：从仓库根目录启动全新解释器、且不向路径注入章节目录时，
直接执行 ``import async_utils`` 必须成功。

如果测试失败，通常是 ``sitecustomize.py`` 或其 ``[tool.setuptools] py-modules`` 声明
被移除，或需要执行 ``uv pip install -e .`` 重新安装 package。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_CHAPTER_DIR = re.compile(r"/\d\d_[^/]+/?$")


def test_chapter_helper_imports_from_repo_root() -> None:
    # 继承真实环境，使 Docker CI 中的 PYTHONPATH=/app 保留；同时移除预先注入的章节
    # 目录，确保测试真正覆盖 sitecustomize hook，而不是测试框架添加的路径。
    env = dict(os.environ)
    if pp := env.get("PYTHONPATH"):
        kept = [p for p in pp.split(os.pathsep) if not _CHAPTER_DIR.search(p)]
        env["PYTHONPATH"] = os.pathsep.join(kept)

    # 从数字前缀章节目录中选取具有代表性的同级辅助模块
    code = "import async_utils, limit_orderbook; print('ok')"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, (
        "Bare chapter-helper import failed from the repo root — the "
        "sitecustomize path hook is not active.\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
