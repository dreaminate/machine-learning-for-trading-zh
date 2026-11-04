"""检查：已验证的 Notebook 不得被意外改动。

验证是针对文件某个精确版本作出的断言。在截至 2026-08-06 的七天中，有四次
“把所有内容调整到标准”的批量提交改动了已经验证的 Notebook；PR #478 一次提交就改动了
45 份中的 34 份，使每个原有判定静默地不再描述任何现存内容。工具没有察觉，
因为没有任何地方记录经过验证的是哪个版本。

``.verified-notebooks.tsv`` 记录这一信息：每个已验证 Notebook 占一行，保存验证者确认时
``.py`` 的 Git blob 哈希。若提交改动了清单中的 ``.py`` 却保留原有记录，本检查会使提交失败。
仍然可以撤销验证，但必须明确进行：在同一提交中删除或更新对应行，使其进入审查者可见的差异。

用法::

    uv run python .github/scripts/check_verified_notebooks.py            # 暂存改动
    uv run python .github/scripts/check_verified_notebooks.py --audit    # 工作树与清单对比
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / ".verified-notebooks.tsv"
HEADER = ("path", "py_blob", "verified_at", "verifier")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout


def _parse(text: str) -> dict[str, str]:
    """从清单文本解析 path -> py_blob，跳过空行和表头。"""
    rows: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if parts[0] == HEADER[0]:
            continue
        if len(parts) < 2:
            raise SystemExit(f"{MANIFEST.name}: malformed row: {line!r}")
        rows[parts[0]] = parts[1]
    return rows


def _index_blobs(paths: list[str]) -> dict[str, str]:
    """path -> Git 将为其提交的 blob。缺失意味着提交中没有该文件。

    查询清单中的路径，而非暂存路径，才能发现删除和重命名。两者都会使索引中的已记录路径
    不再有 blob；重命名还会将相同内容写到清单无法担保的位置，
    因此只看哪些内容发生了变化，无法将这两种情况与“仍然存在”区分开。
    """
    if not paths:
        return {}
    out = _git("ls-files", "--stage", "-z", "--", *paths)
    blobs: dict[str, str] = {}
    for entry in out.split("\0"):
        if not entry:
            continue
        meta, _, path = entry.partition("\t")
        fields = meta.split()
        if len(fields) >= 2 and path:
            blobs[path] = fields[1]
    return blobs


def main(argv: list[str]) -> int:
    if not MANIFEST.exists():
        return 0

    audit = "--audit" in argv
    if audit:
        recorded = _parse(MANIFEST.read_text())
        moved = []
        for path, blob in recorded.items():
            target = REPO_ROOT / path
            if not target.exists():
                moved.append((path, blob, "GONE", "no such file in the worktree"))
            elif _git("hash-object", str(target)).strip() != blob:
                moved.append((path, blob, "CHANGED", "worktree differs"))
        for path, blob, kind, why in moved:
            print(f"{kind:8} {path}  verified at {blob[:8]}, {why}")
        print(f"--- {len(moved)} of {len(recorded)} verified notebooks have moved ---")
        return 1 if moved else 0

    # 按本提交完成后的状态读取清单：在此删除或更新一行，表示明确接受该变化。
    after = _parse(_git("show", ":" + MANIFEST.name) or MANIFEST.read_text())

    violations = []
    blobs = _index_blobs(list(after))
    for path, recorded in after.items():
        staged = blobs.get(path)
        if staged != recorded:
            violations.append((path, recorded, staged))

    if not violations:
        return 0

    print("a verified notebook is being changed while its verification still stands:")
    for path, recorded, staged in violations:
        wrote = f"this commit writes {staged[:8]}" if staged else "this commit removes it"
        print(f"  {path}\n      verified at {recorded[:8]}, {wrote}")
    print(
        f"\nA verdict describes one exact version of the file. Changing it here voids the verdict\n"
        f"without saying so, which is how four batch rewrites erased ~30 verifications in the week\n"
        f"to 2026-08-06.\n"
        f"\nIf the change is intended, drop or update the row in {MANIFEST.name} in this same commit\n"
        f"and re-run the verifier afterwards. If it is not, unstage the notebook.\n"
        f"A renamed notebook is a removal here and an unverified file at the new path: move the\n"
        f"row too, and it is the verifier who decides whether the verdict survives the move."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
