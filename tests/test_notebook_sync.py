"""门禁：已提交 notebook 必须由当前 ``.py`` 源文件按生产参数执行得到。

已盖 stamp 的 notebook 在 ``metadata.ml4t_provenance`` 中记录配对 ``.py`` 的 git
blob，以及运行是否使用生产参数。如果任一已盖 stamp 的 notebook 已过期（执行后
``.py`` 又发生变化），或来自 TEST 模式运行，本测试就会失败。

未盖 stamp 的 notebook 暂不判定失败，因为该机制逐步采用；notebook 通过规范路径
重新运行后再补 stamp。stamp 与检查工具见 ``scripts/notebook_provenance.py``。盖章命令：

    uv run python scripts/notebook_provenance.py stamp <nb.ipynb> --executor <env>
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from notebook_provenance import check_all  # noqa: E402


def test_stamped_notebooks_are_current_and_production() -> None:
    stale, testmode, _unverified = check_all(strict=False)
    assert not stale and not testmode, (
        "Committed notebooks are out of sync with their source .py:\n"
        + (
            "  STALE (re-run in the canonical env):\n    " + "\n    ".join(stale) + "\n"
            if stale
            else ""
        )
        + (
            "  TEST-MODE (must be a production run):\n    " + "\n    ".join(testmode)
            if testmode
            else ""
        )
    )
