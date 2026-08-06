"""为 notebook 补充缺失的 Papermill parameters 单元。

已有 ``# %% tags=["parameters"]`` 单元的 notebook 会被跳过。对于缺失该单元的
notebook，脚本在第一个代码单元之后插入空 parameters 单元；若能识别 import 块，
则插入到 import 之后。

用法：
    uv run python tests/add_missing_parameters_cells.py [--dry-run]
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
DRY_RUN = "--dry-run" in sys.argv

# Parameters 单元模板
PARAMS_CELL = """
# %% tags=["parameters"]
# Production defaults — Papermill injects overrides for CI
"""


def find_notebooks() -> list[Path]:
    """查找所有缺少 parameters 单元的 Jupytext notebook。"""
    notebooks = []
    for d in sorted(REPO_ROOT.glob("[0-9]*_*")):
        notebooks.extend(sorted(d.glob("**/*.py")))
    for d in sorted((REPO_ROOT / "case_studies").glob("*")):
        if d.is_dir() and d.name not in ("utils", "__pycache__"):
            notebooks.extend(sorted(d.glob("**/*.py")))

    missing = []
    for nb in notebooks:
        content = nb.read_text()
        if "# %%" not in content:
            continue
        if 'tags=["parameters"]' in content or "tags=['parameters']" in content:
            continue
        missing.append(nb)
    return missing


def add_parameters_cell(nb_path: Path) -> bool:
    """在第一个代码单元后插入 parameters 单元。

    具体做法是找到第一个 ``# %%`` 代码单元（排除 Markdown 与文件头），并在其后
    插入 parameters 单元。如果第一个代码单元包含 import，则放到 import 块之后。
    """
    content = nb_path.read_text()
    lines = content.split("\n")

    # 查找插入位置：第一个代码单元之后。跳过文件头（---/Jupyter 元数据）与 Markdown 单元。
    in_header = False
    found_first_code = False
    insert_after = None

    for i, line in enumerate(lines):
        stripped = line.strip()

        # 跟踪 Jupytext 文件头
        if i == 0 and stripped == "# ---":
            in_header = True
            continue
        if in_header:
            if stripped == "# ---":
                in_header = False
            continue

        # 找到代码单元
        if stripped == "# %%" and not found_first_code:
            found_first_code = True
            # 向后查找该单元末尾，即下一个 # %% 或文件末尾
            for j in range(i + 1, len(lines)):
                if lines[j].strip().startswith("# %%"):
                    insert_after = j
                    break
            else:
                insert_after = len(lines)
            break

    if insert_after is None:
        return False

    # 插入 parameters 单元
    new_lines = (
        lines[:insert_after] + PARAMS_CELL.rstrip().split("\n") + [""] + lines[insert_after:]
    )
    new_content = "\n".join(new_lines)

    if not DRY_RUN:
        nb_path.write_text(new_content)
    return True


def main():
    missing = find_notebooks()
    print(f"Found {len(missing)} notebooks missing parameters cell")
    if DRY_RUN:
        print("(dry run — no changes)")

    modified = 0
    for nb in missing:
        rel = nb.relative_to(REPO_ROOT)
        ok = add_parameters_cell(nb)
        status = "ADDED" if ok else "SKIPPED"
        if ok:
            modified += 1
        print(f"  {status}: {rel}")

    print(f"\nModified: {modified}/{len(missing)}")


if __name__ == "__main__":
    main()
