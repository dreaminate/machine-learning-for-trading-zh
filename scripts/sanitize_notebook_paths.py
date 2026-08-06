"""从已提交 notebook 输出中清除机器相关的绝对路径。

在贡献者机器上执行 notebook 时，``/home/<user>/ml4t/code/...`` 等绝对路径会写入单元格
输出和 Papermill metadata。读者不应看到这些本机信息。本工具原地改写：

* 仓库内部路径改为仓库相对路径，与 ``utils.paths.display_path`` 一致；
* ``~/ml4t`` 下的其他路径改为以 ``~`` 开头的通用路径。

工具直接编辑 ``.ipynb`` 原始文本，不重新序列化 JSON，因此差异仅包含被替换的字符串；
格式、key 顺序和输出保持不变。

操作幂等，重复运行不会继续改动。配套测试 ``tests/test_notebook_output_hygiene.py``
会在仍有泄漏时使 CI 失败。

用法：
    uv run python scripts/sanitize_notebook_paths.py            # 原地改写
    uv run python scripts/sanitize_notebook_paths.py --check    # 仅报告；存在问题时退出码为 1
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# 按顺序应用规则，前面的长匹配优先。两个仓库根前缀映射为空字符串，使路径变为仓库相对路径
# `third_edition/code` 是旧目录结构，仍残留在部分 Papermill metadata 中
# ``/home/<user>/`` 使用通用匹配而非指定用户名，因此贡献者或 CI runner 的路径，
# 例如 /home/runner/...，都会被清理并纳入 CI 检查
REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"/home/[^/]+/ml4t/third_edition/code/"), ""),
    (re.compile(r"/home/[^/]+/ml4t/code/"), ""),
    # Docker 容器仓库根目录：在 ml4t-gpu 镜像运行的 GPU notebook，
    # 例如第 12 章 02_gbm_comparison，会把容器工作目录 /app 写入输出
    (re.compile(r"/app/"), ""),
    (re.compile(r"/home/[^/]+/ml4t/"), "~/ml4t/"),
    (re.compile(r"/home/[^/]+/"), "~/"),
]

SKIP_PARTS = {"_reference", ".venv", ".git"}


def _iter_notebooks() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith("_executed_"):
            continue
        out.append(p)
    return sorted(out)


def sanitize_text(text: str) -> tuple[str, int]:
    n = 0
    for pat, new in REPLACEMENTS:
        text, k = pat.subn(new, text)
        n += k
    return text, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if any leak found")
    args = ap.parse_args()

    dirty: list[tuple[Path, int]] = []
    for nb in _iter_notebooks():
        raw = nb.read_text(encoding="utf-8")
        new, n = sanitize_text(raw)
        if n:
            dirty.append((nb.relative_to(REPO_ROOT), n))
            if not args.check:
                nb.write_text(new, encoding="utf-8")

    if not dirty:
        print("clean: no /home/<user> paths in any notebook")
        return 0

    verb = "would rewrite" if args.check else "rewrote"
    total = sum(n for _, n in dirty)
    print(f"{verb} {total} occurrence(s) across {len(dirty)} notebook(s):")
    for rel, n in dirty:
        print(f"  {n:4d}  {rel}")
    return 1 if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
