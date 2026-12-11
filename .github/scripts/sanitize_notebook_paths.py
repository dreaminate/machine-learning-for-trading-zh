"""Strip machine-specific absolute paths from committed notebook outputs.

Notebooks executed on a contributor's machine bake absolute paths
(``/home/<user>/ml4t/code/...``) into committed cell outputs and into the
``papermill`` execution metadata. Readers should never see those. This tool
rewrites them in place:

* repo-internal paths -> repo-relative (matching ``utils.paths.display_path``)
* anything else under ``~/ml4t`` -> a ``~``-prefixed generic path
* a scratch root under ``/tmp`` -> ``~/scratch/``, except the two shapes that are
  not machine-specific (see ``REPLACEMENTS``)

Outputs and metadata only; ``source`` is never touched
------------------------------------------------------

A notebook's ``source`` is code the reader runs, and a path in it can be load
bearing. An earlier version of this script rewrote the raw ``.ipynb`` text and so
rewrote source along with everything else: it turned the real Docker mount path
in ``02_financial_data_universe/16_provider_comparison`` into a relative path.
That is why the companion test was deselected in CI rather than fixed.

So the notebook is parsed, and only strings reachable through notebook metadata,
cell metadata and cell outputs are candidates. Two strings in this repository's
source survive precisely because of that: the mount path above, and a comment in
``12_gradient_boosting/02_gbm_comparison`` that names ``/app/`` to explain it.

Image payloads are outputs and are never rewritten
--------------------------------------------------

A figure is stored in its cell's outputs as base64, and base64's alphabet
includes ``/``, ``a`` and ``p``, so a long enough payload contains ``/app/`` by
chance - roughly once per quarter-megabyte. Treating that as a Docker mount path
and deleting it removes five characters from the encoding, which both corrupts the
image and leaves a length no longer divisible by four, so the payload stops
decoding at all and the rendered page shows a broken figure. Measured on
``case_studies/etfs/05_evaluation``: one 244,684-character PNG, one chance
occurrence, and the result did not decode.

Nothing announces this. The notebook still parses, the cell still has an output,
and the only symptom is an image that fails to draw. So binary payloads are held
out of the candidate set by MIME type, and ``_assert_binary_intact`` re-reads the
rewritten text and compares every one of them byte for byte before it is returned.

The rewrite itself is still done on the raw text, one substring at a time, so the
diff is the replaced paths and nothing else - no JSON reserialization, no
reflowed formatting, no reordered keys. A string that also occurs inside the
notebook's source is skipped and reported instead of replaced, because a raw-text
edit cannot tell the two occurrences apart. Nothing in the repository trips that
today; the check is here so the guarantee holds without being re-verified by hand.

Idempotent: running twice is a no-op. A companion test
(``tests/test_notebook_output_hygiene.py``) fails CI if any leak survives.

Usage:
    uv run python .github/scripts/sanitize_notebook_paths.py            # rewrite in place
    uv run python .github/scripts/sanitize_notebook_paths.py --check    # report only, exit 1 if dirty
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# 按顺序应用，靠前的较长规则优先。两个仓库根目录前缀映射为 ""，使路径变为仓库相对路径。
# `third_edition/code` 是过时的旧布局，仍残留在部分 Papermill 元数据中。
# 匹配 Linux 的 ``/home/<user>/`` 和 macOS 的 ``/Users/<user>/``，使贡献者或 CI 运行器的路径
# （如 /home/runner/...）都得到清理并受到 CI 检查。
REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"/(?:home|Users)/[^/]+/ml4t/third_edition/code/"), ""),
    (re.compile(r"/(?:home|Users)/[^/]+/ml4t/code/"), ""),
    # 工作树也是仓库根目录。`~/ml4t/public` 是主检出目录，`~/ml4t/public-<lane>`
    # 是各工作线的工作树，因此两者都像上方两个仓库根目录一样映射为 ""，
    # 而不会落入通用的 `~/ml4t/` 规则；后者会去除用户名却保留工作线名称，
    # 而这个目录只存在于一台机器上，属于某条工作线，不属于本书。
    #
    # 第二种写法并不多余。自引入工作树起，下方的通用规则一直把第一种写法变成第二种，
    # 因此 410 份已提交 Notebook 已带有 `~/` 形式，下游却完全看不到：
    # `nbcheck` 的 ABSOLUTE_PATH 与本文件自身的 CI 检查都只匹配 `/home/` 形式。
    # 没有第二条规则，扫描就找不到任何要修复的内容。
    #
    # 可选工作线后缀后的 `(?=/)` 用于排除假设存在的 `~/ml4t/publications/`；
    # 单独的 `public[^/]*` 会把它也匹配进去。
    (re.compile(r"/(?:home|Users)/[^/]+/ml4t/public(?:-[A-Za-z0-9._-]+)?/"), ""),
    (re.compile(r"~/ml4t/public(?:-[A-Za-z0-9._-]+)?/"), ""),
    # Docker 容器内的仓库根目录：GPU Notebook（如在 ml4t-gpu 镜像中运行的第 12 章
    # 02_gbm_comparison）会把容器工作目录 /app 写入输出。
    (re.compile(r"/app/"), ""),
    (re.compile(r"/(?:home|Users)/[^/]+/ml4t/"), "~/ml4t/"),
    (re.compile(r"/(?:home|Users)/[^/]+/"), "~/"),
    # /tmp 下的临时根目录。在发现的四种形式中，两种属于泄漏，另两种不是，
    # 因此下方规则带有位置约束，并按名称排除两种例外，而非依赖规则顺序：
    #
    # 改写：智能体会话的临时工作区，其路径带有用户 ID、工作目录 slug 和会话 UUID；
    #   以及维护者从 /tmp 执行的暂存 Notebook 或输出目录，其名称随会话变化，
    #   因此没有稳定的替代名称；
    # 保留：`/tmp/ml4t-test-output...`，它是文档规定的测试输出目录
    #   （`AGENTS.md`，"Output isolation"），所以 Notebook 打印它是在展示真实配置；
    #   另一个是 `/tmp/ipykernel_<pid>/`，这是 IPython 在每个用户内核中命名单元格的方式，
    #   并非某一机器的布局，而且会出现在读者可能需要追踪的回溯信息中。
    #
    # `(?<![\w.~-])` 要求匹配位置是文件系统根路径：没有它，已改写的
    # `~/.claude/jobs/<id>/tmp/run.ipynb` 中的 `/tmp/` 会被再次改写，
    # 将一个 `~` 拼进路径中间。防止规则触及 base64 载荷的并不是这个位置约束：
    # `+` 和 `/` 都属于 base64 字符集，也都满足它。真正起作用的是上方的 MIME 过滤器，
    # 此列表中的每条规则都依赖它；`t`、`m` 和 `p` 与 `a`、`p` 一样，都是 base64 字符。
    (re.compile(r"(?<![\w.~-])/tmp/claude-\d+/[^/\s]+/[0-9a-fA-F-]{36}/scratchpad/"), "~/scratch/"),
    (re.compile(r"(?<![\w.~-])/tmp/claude-\d+/"), "~/scratch/"),
    (re.compile(r"(?<![\w.~-])/tmp/(?!ml4t-test-output|ipykernel_)"), "~/scratch/"),
]

SKIP_PARTS = {"_reference", ".venv", ".git"}

# nbformat 以 base64 编码而非文本存储的输出 MIME 类型。
# 路径规则若在其中触发，匹配到的是编码，而非路径。
BINARY_MIME = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/bmp",
        "image/tiff",
        "application/pdf",
    }
)


def _ignored_notebooks() -> set[Path]:
    """Git 配置为忽略、且未受版本控制的 Notebook，也就是读者不会获得的文件。

    Papermill 在每次执行时，会在 Notebook 旁暂存 `.<name>.papermill.<pid>.ipynb`，
    若运行被终止，就会将其留下。这些被 gitignore 忽略的临时文件包含执行中的 `tags: []`
    和机器路径；这里的检查过去却把它们当成仓库的一部分。因此，近期执行过 Notebook 的工作副本
    会无法通过检查，而全新克隆的 CI 却能通过。即使文件匹配忽略规则，只要仍受版本控制，
    就仍在检查范围内，因为它会到达读者手中。Git 检出目录之外不忽略任何文件，扫描所有 Notebook。
    """
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "*.ipynb"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {REPO_ROOT / name for name in listed.split("\0") if name}


def _iter_notebooks() -> list[Path]:
    ignored = _ignored_notebooks()
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith("_executed_"):
            continue
        # `nb-run.sh` 会在正在运行的 Notebook 旁写入 `.<stem>.build.<pid>.ipynb` 和
        # `.<stem>.papermill.<pid>.ipynb`，并在退出时删除它们。它们属于那次运行，
        # 而非本脚本修复的工作树；同目录的并发运行可能在本次遍历与下方读取之间删除其中一个。
        # 2026-09-08，这种竞态同时影响了四份教学 Notebook：正常的 `12_kalshi_prediction_markets`
        # 运行打印了指向 `11_defi_tvl_evaluation` 构建文件的 `FileNotFoundError`，
        # 扫描在清理 kalshi 自身输出前就终止，但运行仍以状态码 0 退出，Notebook 却已与来源记录不符。
        if p.name.startswith("."):
            continue
        if p in ignored:
            continue
        out.append(p)
    return sorted(out)


def iter_committed_notebooks() -> list[Path]:
    """将 ``_iter_notebooks`` 限定为 Git 跟踪的文件。

    两者有意不同。本脚本修复工作树，因此必须能看到尚未加入 Git 的 Notebook，
    那正是最需要修复的时刻。针对*已提交*内容作断言的测试则不能看到它：
    否则某个工作树中的未跟踪临时副本会使检查失败，而只检出受版本控制文件的 CI
    永远不会因同一文件失败，作者也就无法复现。
    2026-08-25 在 `cs6/cme_futures` 的实测表明，`.workspace/preserved/` 下遗留的副本
    使本地 `test_no_empty_cell_tags_in_committed_notebooks` 失败，
    但同一提交的 `test-unit` 却通过。
    """
    listed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", "*.ipynb"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tracked = {REPO_ROOT / name for name in listed.split("\0") if name}
    return [path for path in _iter_notebooks() if path in tracked]


def sanitize_text(text: str) -> tuple[str, int]:
    """对一个字符串应用路径规则，不判断它来自何处。"""
    n = 0
    for pat, new in REPLACEMENTS:
        text, k = pat.subn(new, text)
        n += k
    return text, n


def _strings(obj: object, out: list[str]) -> None:
    """从 ``obj`` 可访问的每个字符串。"""
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            _strings(item, out)
    elif isinstance(obj, dict):
        for value in obj.values():
            _strings(value, out)


def _binary_payloads(nb: dict) -> list[str]:
    """按单元格顺序获取 Notebook 中每个 base64 输出载荷。"""
    out: list[str] = []
    for cell in nb.get("cells", []):
        for output in cell.get("outputs", []):
            data = output.get("data") or {}
            for mime in BINARY_MIME & data.keys():
                payload = data[mime]
                out.append(payload if isinstance(payload, str) else "".join(payload))
    return out


def _output_strings(outputs: list, into: list[str]) -> None:
    """一个单元格输出中的字符串，不含 base64 图像载荷。

    按 MIME 类型而非字符串外观跳过载荷，因为它不应被处理的原因是它属于编码而非文字，
    并不是它碰巧很长或看起来像 base64。
    """
    for output in outputs:
        for key, value in output.items():
            if key != "data":
                _strings(value, into)
                continue
            for mime, payload in value.items():
                if mime not in BINARY_MIME:
                    _strings(payload, into)


def _partition(nb: dict) -> tuple[list[str], list[str]]:
    """（本工具可以改写的字符串，必须保持不变的字符串）。

    第二个列表是 Notebook 的 ``source``。第一个列表的所有内容只可通过 Notebook 元数据、
    单元格元数据或单元格输出访问，并基于本文件开头所述原因排除 base64 图像载荷。
    """
    rewritable: list[str] = []
    protected: list[str] = []
    _strings(nb.get("metadata", {}), rewritable)
    for cell in nb.get("cells", []):
        _strings(cell.get("metadata", {}), rewritable)
        _output_strings(cell.get("outputs", []), rewritable)
        _strings(cell.get("source", []), protected)
    return rewritable, protected


def _assert_binary_intact(before: dict, raw: str) -> None:
    """每个 base64 载荷在改写后都保持不变，否则不写入任何内容。

    上方的 MIME 过滤器负责将载荷排除在候选集合之外。此检查验证过滤确实生效，
    且针对改写后的文本而非计划运行，因此未来若某条规则以其他方式触及载荷，
    就会在这里发现，而非等到呈现页面时才发现。
    """
    after = _binary_payloads(json.loads(raw))
    expected = _binary_payloads(before)
    if after != expected:
        moved = sum(1 for a, b in zip(expected, after, strict=False) if a != b)
        raise AssertionError(
            f"the rewrite changed {moved} base64 output payload(s): a path rule matched "
            "inside an encoding rather than inside a path, which corrupts the figure"
        )


def _encoded(text: str) -> str:
    """``text`` 在 JSON 字符串字面量中的形式，不包含引号。"""
    return json.dumps(text)[1:-1]


def sanitize_notebook(raw: str) -> tuple[str, int, list[str]]:
    """改写单个 Notebook 输出和元数据中的机器专属路径。

    参数：
        raw：Notebook 文件的文本。

    返回：
        （新文本、改写的路径数、因 Notebook 的 ``source`` 也包含它们而跳过的字符串数）。
    """
    parsed = json.loads(raw)
    rewritable, protected = _partition(parsed)
    protected_encoded = [_encoded(s) for s in protected]

    targets = {value: sanitize_text(value) for value in rewritable}
    targets = {value: cleaned for value, (cleaned, n) in targets.items() if n}

    replaced = 0
    skipped: list[str] = []
    # 先处理最长字符串：一个泄漏字符串经常是另一个的子串，
    # 若先改写较短者，就无法再找到较长者。
    for original in sorted(targets, key=len, reverse=True):
        encoded = _encoded(original)
        if any(encoded in candidate for candidate in protected_encoded):
            skipped.append(original)
            continue
        occurrences = raw.count(encoded)
        raw = raw.replace(encoded, _encoded(targets[original]))
        replaced += occurrences * sanitize_text(original)[1]
    _assert_binary_intact(parsed, raw)
    return raw, replaced, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if any leak found")
    # 指定 Notebook，使刚生成某份 Notebook 的调用者可以只清理这一份。
    # `run-production-notebook.sh` 就是在移除 Papermill 单元格残留与写入来源记录之间这样做的；
    # 若不传参数，运行一份 Notebook 就会附带改写目录树中的每一份 Notebook。
    ap.add_argument("notebooks", nargs="*", type=Path, help="default: every tracked notebook")
    args = ap.parse_args()

    targets = [p.resolve() for p in args.notebooks] if args.notebooks else _iter_notebooks()

    dirty: list[tuple[Path, int]] = []
    blocked: list[tuple[Path, str]] = []
    for nb in targets:
        try:
            raw = nb.read_text(encoding="utf-8")
        except FileNotFoundError:
            # 只有路径在遍历时存在、现在却已消失时才会到达这里，说明它由另一个进程管理。
            # 跳过这样的单个文件是正确做法；让整个扫描失败，会使排序在它之后的每份 Notebook 都未获清理。
            if args.notebooks:
                raise
            continue
        new, n, skipped = sanitize_notebook(raw)
        blocked += [(nb.relative_to(REPO_ROOT), s) for s in skipped]
        if n:
            dirty.append((nb.relative_to(REPO_ROOT), n))
            if not args.check:
                nb.write_text(new, encoding="utf-8")

    if blocked:
        print("NOT rewritten - the same string appears in the notebook's source.")
        print("Remove it by hand or re-execute the notebook; this tool cannot tell the")
        print("two occurrences apart:")
        for rel, s in blocked:
            print(f"  {rel}\n    {s}")

    if dirty:
        verb = "would rewrite" if args.check else "rewrote"
        total = sum(n for _, n in dirty)
        print(f"{verb} {total} occurrence(s) across {len(dirty)} notebook(s):")
        for rel, n in dirty:
            print(f"  {n:4d}  {rel}")

    if not dirty and not blocked:
        scope = "the named notebook(s)" if args.notebooks else "any notebook"
        print(f"clean: no machine-specific paths in {scope}'s outputs or metadata")

    return 1 if blocked or (args.check and dirty) else 0


if __name__ == "__main__":
    sys.exit(main())
