"""从 Jupytext `.py` 源文件同步配对的 Jupyter notebook（`.ipynb`）。

仓库使用 Jupytext percent 格式保存 notebook：`.py` 是唯一事实来源，`.ipynb` 是生成文件。
当 `.ipynb` 落后于 `.py` 时，可运行本脚本从配对 `.py` 重新生成。

从仓库根目录运行：
    uv run python scripts/sync_notebooks.py            # 正向同步 .py → .ipynb
    uv run python scripts/sync_notebooks.py --check    # 仅报告漂移
    uv run python scripts/sync_notebooks.py --safe-only  # 只同步纯文档漂移
    uv run python scripts/sync_notebooks.py 19_risk_management   # 仅处理一个目录

漂移检测基于内容，直接比较 `.py` 与 `.ipynb` 的代码单元格，不依赖文件 mtime；
`git clone` 或 `git checkout` 后的 mtime 顺序并不稳定。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_PARTS = {".venv", ".git", "__pycache__", "archive", "_archive", "node_modules"}


def _is_jupytext_paired_py(py: Path) -> bool:
    """启发式判断 Jupytext percent `.py`。

    文件应含 Jupytext header（`# ---` ... `jupytext:` ... `# ---`），或至少一个
    `# %%` 单元格标记。
    """
    try:
        with py.open("r", encoding="utf-8") as f:
            head = f.read(4096)
    except (OSError, UnicodeDecodeError):
        return False
    return "# %%" in head or "jupytext:" in head


def find_paired(root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_PARTS]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            py = Path(dirpath) / name
            ipynb = py.with_suffix(".ipynb")
            if not ipynb.exists():
                continue
            if not _is_jupytext_paired_py(py):
                continue
            pairs.append((py, ipynb))
    return pairs


def ipynb_code_cells(ipynb: Path) -> list[str]:
    """读取 .ipynb 代码单元格源文本，跳过 Papermill 注入单元格。

    使用 `-p` 运行时，Papermill 会在开头插入带 metadata tag 的
    `injected-parameters` 单元格。它属于运行时文件，不是作者源内容，因此比较 .py 前排除。
    """
    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    cells: list[str] = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        tags = (c.get("metadata") or {}).get("tags") or []
        if "injected-parameters" in tags:
            continue
        cells.append("".join(c.get("source", [])))
    return cells


def py_code_cells(py: Path) -> list[str]:
    """从 Jupytext percent .py 文件提取代码单元格。

    单元格由 `# %%` 分隔；除非标记行包含 `[markdown]` 或 `[raw]`，否则视为代码单元格。
    """
    cells: list[str] = []
    current: list[str] = []
    in_code = False
    for raw in py.read_text(encoding="utf-8").splitlines():
        if raw.startswith("# %%"):
            if in_code and current:
                cells.append("\n".join(current).strip())
            current = []
            in_code = "[markdown]" not in raw and "[raw]" not in raw
            continue
        if in_code:
            current.append(raw)
    if in_code and current:
        cells.append("\n".join(current).strip())
    return [c for c in cells if c]


def code_drift(py: Path, ipynb: Path) -> bool:
    """当 .py 代码单元格与 .ipynb 内嵌代码不一致时返回 True。

    两侧都忽略空单元格。执行中途停止时 Papermill 会注入空的
    `papermill-error-cell` 占位符，不应将其判定为作者修改造成的漂移。
    """
    py_cells = [c.strip() for c in py_code_cells(py) if c.strip()]
    nb_cells = [c.strip() for c in ipynb_code_cells(ipynb) if c.strip()]
    return py_cells != nb_cells


def has_outputs(ipynb: Path) -> bool:
    nb = json.loads(ipynb.read_text(encoding="utf-8"))
    return any(c.get("cell_type") == "code" and c.get("outputs") for c in nb.get("cells", []))


@dataclass
class Drift:
    py: Path
    ipynb: Path
    direction: str  # "py_newer" | "ipynb_newer"
    code_diff: bool
    outputs: bool

    @property
    def category(self) -> str:
        if not self.code_diff:
            return "doc_only"
        if self.outputs:
            return "code_drift_with_outputs"
        return "code_drift_no_outputs"


def classify(py: Path, ipynb: Path) -> Drift | None:
    """基于内容进行漂移分类。

    漂移完全由源单元格比较决定，不信任 mtime。全新 `git checkout` 会以不确定顺序同时
    写入两个文件，Papermill 执行也会在作者未改代码时更新 `.ipynb` mtime。代码一致时
    无论 mtime 顺序均返回 None；代码不一致时才用 mtime 辅助判断方向。
    """
    cd = code_drift(py, ipynb)
    if not cd:
        return None

    py_mt = py.stat().st_mtime
    nb_mt = ipynb.stat().st_mtime
    direction = "ipynb_newer" if nb_mt > py_mt else "py_newer"

    return Drift(
        py=py,
        ipynb=ipynb,
        direction=direction,
        code_diff=cd,
        outputs=has_outputs(ipynb),
    )


def sync_one(py: Path) -> tuple[bool, str]:
    # 单元格结构一致时，--update 保留现有输出；无法保留时回退到完整重新生成
    result = subprocess.run(
        ["uv", "run", "jupytext", "--update", "--to", "ipynb", str(py)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return False, (result.stderr or result.stdout).strip()

        # Jupytext 有时判定 .ipynb 已同步而不写文件。此时将 .ipynb mtime 更新为与 .py
        # 一致，使后续 mtime 检查识别为同步状态
    ipynb = py.with_suffix(".ipynb")
    if ipynb.exists() and ipynb.stat().st_mtime < py.stat().st_mtime:
        py_mt = py.stat().st_mtime
        os.utime(ipynb, (py_mt, py_mt))
    return True, (result.stderr or result.stdout).strip()


def print_group(label: str, drifts: list[Drift]) -> None:
    if not drifts:
        return
    print(f"\n  {label} ({len(drifts)}):")
    for d in drifts:
        arrow = "←" if d.direction == "ipynb_newer" else "→"
        print(f"    {d.py.relative_to(REPO_ROOT)}  [.py {arrow} .ipynb]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=str(REPO_ROOT),
        help="Directory (or single .py / .ipynb file) to scan. Default: repo root.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report drift but do not regenerate.",
    )
    parser.add_argument(
        "--safe-only",
        action="store_true",
        help="Sync only doc-only drift (preserves outputs); skip code-drift entries.",
    )
    args = parser.parse_args()

    target = Path(args.path).resolve()
    if not target.exists():
        print(f"error: {target} does not exist", file=sys.stderr)
        return 2

    if target.is_file():
        py = target.with_suffix(".py")
        ipynb = target.with_suffix(".ipynb")
        if not (py.exists() and ipynb.exists()):
            print(f"error: {target} has no paired .py/.ipynb sibling.", file=sys.stderr)
            return 2
        if not _is_jupytext_paired_py(py):
            print(
                f"error: {py} is not a Jupytext-paired percent script.",
                file=sys.stderr,
            )
            return 2
        pairs = [(py, ipynb)]
    else:
        pairs = find_paired(target)

    if not pairs:
        print(f"No paired .py/.ipynb pairs found under {target}.")
        return 0

    drifts = [d for d in (classify(py, ipynb) for py, ipynb in pairs) if d is not None]
    py_newer = [d for d in drifts if d.direction == "py_newer"]
    ipynb_newer_drift = [d for d in drifts if d.direction == "ipynb_newer"]
    print(
        f"Found {len(pairs)} paired notebook(s); {len(drifts)} with drift "
        f"({len(py_newer)} .py-newer, {len(ipynb_newer_drift)} .ipynb-newer)."
    )

    code_drift_with_outputs = [d for d in py_newer if d.category == "code_drift_with_outputs"]
    code_drift_no_outputs = [d for d in py_newer if d.category == "code_drift_no_outputs"]
    doc_only = [d for d in py_newer if d.category == "doc_only"]

    if args.check:
        print_group("CODE-DRIFT, outputs likely stale (rerun needed)", code_drift_with_outputs)
        print_group("CODE-DRIFT, no outputs (safe to sync forward)", code_drift_no_outputs)
        print_group("DOC-ONLY (safe to sync forward)", doc_only)
        print_group(
            "REVERSE drift (.ipynb newer than .py — manual review!)",
            ipynb_newer_drift,
        )
        return 1 if drifts else 0

        # 同步模式默认对全部 py_newer 项执行 .py → .ipynb 正向同步
        # 当 .ipynb 比 .py 新时拒绝覆盖，避免丢失工作
    if ipynb_newer_drift:
        print("\nWARNING: .ipynb is newer than .py for the following files:")
        for d in ipynb_newer_drift:
            print(f"  {d.py.relative_to(REPO_ROOT)}")
        print(
            "Sync forward would overwrite these. Resolve manually "
            "(`jupytext --to py <file>.ipynb` to pull notebook edits into .py "
            "after reviewing the diff).",
        )

    if args.safe_only:
        # 仅同步不会使已提交输出失效的正向漂移：纯文档变化，或无输出的代码漂移
        # 跳过带输出的代码漂移和反向漂移
        targets = [d for d in py_newer if d.category in ("doc_only", "code_drift_no_outputs")]
        skipped = len(py_newer) - len(targets)
        if skipped:
            print(f"--safe-only: skipping {skipped} code-drift-with-outputs file(s).")
    else:
        targets = py_newer

    if not targets:
        print("Nothing to sync.")
        return 0 if not ipynb_newer_drift else 1

    failures = 0
    for d in targets:
        ok, msg = sync_one(d.py)
        status = "OK   " if ok else "FAIL "
        print(f"  {status} {d.py.relative_to(REPO_ROOT)}")
        if not ok:
            failures += 1
            print(f"        {msg}")

    if failures:
        print(f"\n{failures} file(s) failed to sync.", file=sys.stderr)
        return 1
    print(f"\nSynced {len(targets)} notebook(s).")
    return 1 if ipynb_newer_drift else 0


if __name__ == "__main__":
    sys.exit(main())
