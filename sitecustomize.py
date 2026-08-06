"""让带编号的章节目录可从任何工作目录导入。

章节目录（例如 ``25_live_trading``）带数字前缀，是为了让仓库按阅读顺序排序。
但该前缀也使它们不是合法 Python package name，因此每章自己的 helper modules
（``async_utils``、``limit_orderbook``、``rl_environments`` 等）无法从仓库根目录
直接导入；只有当当前工作目录恰好是章节目录时才可以导入。Jupyter Lab 和测试
harness 会安排这种工作目录，但从仓库根目录直接运行 ``python`` 或
``docker compose run`` 时不会。

只要 ``sitecustomize`` 出现在 path 上，Python 会在解释器启动时自动导入它。
本模块会在两个受支持环境中加载：

* Docker：仓库 bind-mounted 到 ``/app``，且 ``PYTHONPATH=/app``，因此
  ``/app/sitecustomize.py`` 在启动 path 上。
* 本地 editable install：它在 ``pyproject.toml`` 中声明为 top-level
  ``py-module``，editable finder 会把 ``sitecustomize`` 解析到本文件，
  然后由 ``site`` 在启动时导入。

本模块把每个 ``NN_*`` 章节目录 append 到 ``sys.path``（append 而非 insert，
避免遮蔽 stdlib 或已安装包）。章节 helper module 名称彼此不冲突，因此平铺
append 是明确的。
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent

for _chapter_dir in sorted(_REPO_ROOT.glob("[0-9][0-9]_*")):
    if _chapter_dir.is_dir():
        _entry = str(_chapter_dir)
        if _entry not in sys.path:
            sys.path.append(_entry)
