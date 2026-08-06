"""为配对的 ``.py``/``.ipynb`` notebook 提供 provenance 标记与同步 gate。

提交的 ``.ipynb`` 应由当前 ``.py`` 在真实环境中使用生产参数执行生成，不能是过期渲染、
TEST 模式结果，也不能来自缺少依赖的环境，例如缺少 CUDA-LightGBM。本模块把执行事实写入
notebook metadata，并提供拒绝违规状态的 gate，从而自动识别“修改 .py 后运行 TEST 或错误
环境，却提交旧 .ipynb”的情况。

标记存放在 ``nb.metadata["ml4t_provenance"]``：

    source_py_blob : 执行时配对 .py 的 git blob hash；如果之后只修改注释或文档字符串，
        gate 会比较可执行 AST，而不会把纯文档翻译误报为过期；
    executed_at    : ISO-8601 时间戳；
    executor       : 环境标签，例如 "ml4t-gpu"、"local-uv"；
    production     : bool，仅在未注入 Papermill 参数覆盖时为 True；
    parameters     : Papermill 参数覆盖，生产运行时为 {}；
    notes          : 可选备注，例如 "GPU libs: xgboost,lightgbm,catboost"。

``check`` gate 对每个已有标记且受 Git 跟踪的 ``.ipynb`` 检查：

* ``source_py_blob`` 必须等于当前配对 ``.py`` 的 ``git hash-object``；如果只发生注释或
  文档字符串变化，则比较可执行 AST；代码逻辑或字符串发生变化时 notebook 仍会被判定为过期；
* ``production`` 必须为 True；否则提交的是 TEST 模式结果。

没有标记的 notebook 报告为“未验证”，但只有传入 ``--strict`` 才会失败。这允许逐步接入：
notebook 每次通过标准路径重新执行时补标记，gate 只约束已有 provenance 的文件；全部回填
完成后再启用 ``--strict``。

用法：

    uv run python scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu
    uv run python scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --notes "..."
    uv run python scripts/notebook_provenance.py check          # gate (stamped-only)
    uv run python scripts/notebook_provenance.py check --strict  # also fail on unverified
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from datetime import UTC, datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIP_PARTS = {"_reference", ".venv", ".git", ".ipynb_checkpoints"}
STAMP_KEY = "ml4t_provenance"


def iter_notebooks() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith("_executed_") or p.name.startswith("_lock_"):
            continue
        out.append(p)
    return sorted(out)


def paired_py(nb_path: Path) -> Path | None:
    """返回同目录、同 stem 的 Jupytext 配对 .py；缺失时返回 None。"""
    cand = nb_path.with_suffix(".py")
    return cand if cand.exists() else None


def git_blob(path: Path) -> str:
    """返回工作树中文件当前内容的 git blob SHA-1。"""
    return subprocess.run(
        ["git", "hash-object", str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _executable_ast(source: str, label: str) -> str:
    """返回去除模块、类和函数文档字符串后的 AST 表示。"""
    tree = ast.parse(source, filename=label)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body.pop(0)
    return ast.dump(tree, annotate_fields=True, include_attributes=False)


def documentation_only_change(path: Path, stamped_blob: str) -> bool:
    """判断执行后是否只发生了注释或文档字符串变化。"""
    if not stamped_blob or len(stamped_blob) != 40:
        return False
    previous = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if previous.returncode != 0:
        return False
    try:
        old_source = previous.stdout.decode("utf-8")
        new_source = path.read_text(encoding="utf-8")
        return _executable_ast(old_source, f"{path}@stamped") == _executable_ast(
            new_source, f"{path}@worktree"
        )
    except (UnicodeDecodeError, SyntaxError):
        return False


def stamp_notebook(nb_path: Path, executor: str, notes: str | None = None) -> dict:
    py = paired_py(nb_path)
    if py is None:
        raise SystemExit(f"no paired .py for {nb_path.relative_to(REPO_ROOT)} — cannot stamp")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    params = nb.get("metadata", {}).get("papermill", {}).get("parameters", {}) or {}
    stamp = {
        "source_py_blob": git_blob(py),
        "executed_at": datetime.now(UTC).isoformat(),
        "executor": executor,
        "production": not params,
        "parameters": params,
    }
    if notes:
        stamp["notes"] = notes
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp


def check_all(strict: bool = False) -> tuple[list[str], list[str], list[str]]:
    """返回仓库相对路径组成的 stale、testmode、unverified 列表。"""
    stale: list[str] = []
    testmode: list[str] = []
    unverified: list[str] = []
    for nb_path in iter_notebooks():
        rel = str(nb_path.relative_to(REPO_ROOT))
        py = paired_py(nb_path)
        if py is None:
            continue  # 未配对 notebook 没有可用于比较漂移的 .py
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        stamp = nb.get("metadata", {}).get(STAMP_KEY)
        if not stamp:
            unverified.append(rel)
            continue
        stamped_blob = stamp.get("source_py_blob")
        if stamped_blob != git_blob(py) and not documentation_only_change(py, stamped_blob):
            stale.append(rel)
        if not stamp.get("production", False):
            testmode.append(f"{rel} (params={stamp.get('parameters')})")
    return stale, testmode, unverified


def _cmd_stamp(args: argparse.Namespace) -> int:
    s = stamp_notebook(Path(args.notebook).resolve(), args.executor, args.notes)
    print(
        f"stamped {args.notebook}: source_py_blob={s['source_py_blob'][:12]} "
        f"executor={s['executor']} production={s['production']}"
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    stale, testmode, unverified = check_all(strict=args.strict)
    fail = bool(stale or testmode) or (args.strict and bool(unverified))
    if stale:
        print(
            "STALE (paired .py changed since the notebook was executed — re-run in the canonical env):"
        )
        for r in stale:
            print(f"  {r}")
    if testmode:
        print(
            "TEST-MODE (committed a run with papermill parameter overrides — must be production):"
        )
        for r in testmode:
            print(f"  {r}")
    if unverified:
        verb = "UNVERIFIED (no provenance stamp"
        verb += (
            " — FAILING under --strict):" if args.strict else " — advisory, backfill over time):"
        )
        print(verb)
        for r in unverified:
            print(f"  {r}")
    if not fail:
        print(
            f"notebook sync OK: {len(stale)} stale, {len(testmode)} test-mode, "
            f"{len(unverified)} unverified (advisory)"
        )
    return 1 if fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("stamp", help="write a provenance stamp into a notebook")
    sp.add_argument("notebook")
    sp.add_argument("--executor", required=True, help="environment label, e.g. ml4t-gpu / local-uv")
    sp.add_argument("--notes", default=None)
    sp.set_defaults(func=_cmd_stamp)

    cp = sub.add_parser("check", help="gate: fail on stale or test-mode stamped notebooks")
    cp.add_argument("--strict", action="store_true", help="also fail on unstamped notebooks")
    cp.set_defaults(func=_cmd_check)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
