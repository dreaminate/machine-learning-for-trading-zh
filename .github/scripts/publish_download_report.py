"""将 `download_all.py --report` 发布到 GitHub Actions 运行摘要。

`Reader install` 会访问七个第三方来源。当其中一个不可用时，任务会以退出码报告失败，
而哪个数据集失败就是诊断的关键：一个来源失败意味着应等待其恢复，全部七个失败则指向
运行器的出口网络，需要由我们修复。这一区别原本只存在于步骤日志中；如果日志无法取回
（运行 33988501549 的 `gh run view --log` 没有返回任何内容），就没有留下任何证据。
步骤摘要属于运行自身的记录，可通过 API 独立于日志获取。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def render(report: dict[str, object]) -> str:
    datasets = report.get("datasets") or {}
    failed = report.get("failed") or []
    lines = [
        f"### Free dataset download ({report.get('mode', 'unknown')} mode)",
        "",
        f"{report.get('completed')} of {report.get('total')} datasets arrived.",
        "",
        "| Dataset | Result |",
        "| --- | --- |",
    ]
    lines += [
        f"| {name} | {'OK' if arrived else '**FAILED**'} |" for name, arrived in datasets.items()
    ]
    lines.append("")
    if failed:
        lines += [
            f"Failed: {', '.join(failed)}.",
            "",
            "One source failing is an upstream outage. Every source failing points at "
            "network egress from the runner.",
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    report_path = Path(argv[1]) if len(argv) > 1 else Path("download-report.json")
    if not report_path.is_file():
        print(f"No download report at {report_path}; nothing to publish.")
        return 0

    summary = render(json.loads(report_path.read_text(encoding="utf-8")))
    print(summary)

    destination = os.environ.get("GITHUB_STEP_SUMMARY")
    if not destination:
        return 0
    with Path(destination).open("a", encoding="utf-8") as handle:
        handle.write(summary + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
