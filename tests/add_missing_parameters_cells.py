"""在笔记本中补上缺失的 Papermill 参数单元。

已包含 `# %% tags=["parameters"]` 单元的笔记本会被跳过。
对于缺少该单元的笔记本，脚本会在首个代码单元后插入一个空参数单元
（若能识别出导入语句，则插入到导入语句之后）。

用法：
    uv run python tests/add_missing_parameters_cells.py [--dry-run]
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
DRY_RUN = "--dry-run" in sys.argv

# Parameters cell template
PARAMS_CELL = """
# %% tags=["parameters"]
# Production defaults — Papermill injects overrides for CI
"""


def find_notebooks() -> list[Path]:
    """查找所有缺少参数单元的 Jupytext 笔记本。"""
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
    """在首个代码单元后插入参数单元。

    策略：找到首个 `# %%` 代码单元（不包括 Markdown 单元和文件头），
    并在其后插入参数单元。如果首个代码单元中包含导入语句，则将参数单元
    放在导入语句块之后。
    """
    content = nb_path.read_text()
    lines = content.split("\n")

    # 查找插入位置：首个代码单元之后
    # 跳过：文件头（---/Jupyter 元数据）和 Markdown 单元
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
            # 向后查找该单元的结尾（下一个 # %% 或文件末尾）
            for j in range(i + 1, len(lines)):
                if lines[j].strip().startswith("# %%"):
                    insert_after = j
                    break
            else:
                insert_after = len(lines)
            break

    if insert_after is None:
        return False

    # 插入参数单元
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
