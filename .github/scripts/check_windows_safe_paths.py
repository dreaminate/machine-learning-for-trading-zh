#!/usr/bin/env python3
"""任何受版本控制的路径无法在 Windows 上存在时，检查失败。

Windows 上的 Git 会拒绝检出包含 NTFS 保留字符的路径，因此一个不合法文件名
就会使整个仓库无法在那里克隆，影响的是整个克隆，而非仅一个文件。以下文件就曾如此：

    data/factors/aqr/source/ESG_efficient_frontier_portfolios_vF.xlsx?sc_lang=en

该问题由读者在议题 #433 中报告：`?sc_lang=en` 是被 AQR 下载器带入文件名的 URL 查询字符串。
每个 Windows 读者都会遇到

    error: invalid path 'data/factors/aqr/source/ESG_..._vF.xlsx?sc_lang=en'

因而完全无法检出目录树。

对 `git ls-files` 执行静态检查，不导入模块、不访问网络、不读取数据。
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import defaultdict

# NTFS 保留的字符。省略反斜杠和正斜杠：Git 已使用 `/` 作为分隔符，
# 且会拒绝受版本控制的名称中出现 `\`。
RESERVED_CHARS = set('<>:"|?*') | {chr(c) for c in range(32)}

# 设备名称：无论是否带扩展名、采用何种大小写，都属于保留名称。
RESERVED_NAMES = (
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_RESERVED_CHAR_RE = re.compile(f"[{re.escape(''.join(sorted(RESERVED_CHARS)))}]")


def tracked_paths() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [p for p in out.split("\0") if p]


def check(paths: list[str]) -> list[str]:
    """为每个违规路径返回一行可供人阅读的失败说明。"""
    failures: list[str] = []
    lowered: dict[str, list[str]] = defaultdict(list)

    for path in paths:
        lowered[path.lower()].append(path)

        for segment in path.split("/"):
            bad = sorted({m.group() for m in _RESERVED_CHAR_RE.finditer(segment)})
            if bad:
                shown = ", ".join(repr(c) for c in bad)
                failures.append(f"{path}\n    reserved character(s) on Windows: {shown}")

            # `NUL.txt` 与 `NUL` 一样属于保留名称；判断依据是文件主名。
            if segment.split(".")[0].upper() in RESERVED_NAMES:
                failures.append(f"{path}\n    reserved device name on Windows: {segment!r}")

            # Windows 会静默去除这些字符，因此检出后的名称会不同。
            if segment != segment.rstrip(" .") and segment not in (".", ".."):
                failures.append(f"{path}\n    trailing space or dot: {segment!r}")

    # Windows 文件系统不区分大小写：仅大小写不同的两个路径会在检出时冲突，
    # 其中一个会静默覆盖另一个。
    for group in lowered.values():
        if len(group) > 1:
            failures.append(
                "case-insensitive collision on Windows:\n    " + "\n    ".join(sorted(group))
            )

    return failures


def main() -> int:
    failures = check(tracked_paths())
    if failures:
        print("Tracked paths that break `git clone` on Windows:\n", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print(
            f"\n{len(failures)} problem(s). Rename with `git mv`; a path like this makes the "
            "whole repository unclonable on Windows, not just the file.",
            file=sys.stderr,
        )
        return 1

    print("OK: all tracked paths are valid on Windows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
