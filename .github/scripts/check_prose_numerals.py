#!/usr/bin/env python3
"""检查 Notebook 正文中手写的结果数值。结果应出现在图、表或带 `results` 标签的单元中。

`rules/notebook-standards.md` 的 N1/N2 条款要求，未标记的 Markdown 正文中不能写死结果数值。重新执行 Notebook 时，算出的结果可能变化，手写的数值却不会跟着更新。表格或 `display(Markdown(f"..."))` 显示的值直接来自本次计算，可避免正文和输出不一致。遵守这一约定后，重新渲染时只需核对图表，无需通读正文寻找旧数字。

按 Stefan 于 2026-09-11 确定的范围，只在新增或正在修改的内容上执行规则。`.github/ci/prose-numerals.txt` 按“路径、数值、次数”逐行保存已有记录，字段用制表符分隔。出现新记录或已有记录消失而基线未更新时，检查都会失败。和 `.github/ci/figure-prose-recomputed.txt` 一样，存量随 Notebook 的正常重跑逐步清理，避免为了改一处文字就重跑整本书。

只检查小数和百分比。单独的整数更可能是数量、年份、页码或参数。例如“两层，每层 64 个单元”无需报告。章节或图表的交叉引用，包括范围和列举，以及标题编号、行内代码、数学公式和链接也不计入。

这项机械检查不能判断“集成模型表现更好”这类没有具体数字、却可能随结果变化的结论。该情形属于同一规范第 1012 行的 N8 条款，仍需人工核对。

只使用标准库，扫描时不导入或执行被检查的源文件。运行 `--selftest` 可验证应报告及应豁免的情形。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ALLOWLIST = Path(__file__).resolve().parents[2] / ".github" / "ci" / "prose-numerals.txt"

# 只关注小数和百分比。
# 排除单独整数的原因见模块说明。
NUMERAL = re.compile(r"(?<![\w.$])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?[%％]?(?!\w)", re.ASCII)

# 识别引出交叉引用的词，允许中间出现 Reference、Markdown 强调或标点，例如 “Section 13.9” 和 “**Section Reference**: 8.2”。
XREF_WORDS = (
    r"(?:chapters?|sections?|figures?|tables?|appendix|appendices|equations?|eq\.|§|parts?"
    r"|steps?|listings?|volumes?|editions?|notebooks?|versions?|python|cuda|isbn|rfc|pages?"
    r"|pp\.|图|表|公式|附录|章节参考|对应章节|对应小节|章节位置|书中位置|章节引用|版本)"
)
XREF = re.compile(XREF_WORDS + r"(?:\s*\**\s*references?)?\s*\**\s*[:：.\-]?[\s,]*$", re.I)
# 识别连续引用的上一项，使 “19.4 (drawdowns and recovery), 19.7” 能回溯到引出它的 “Sections”。
XREF_RUN = re.compile(
    r"[\d.]+\s*(?:\([^()]*\)|（[^（）]*）)?\s*(?:[-–—,&、，至及和]|\bto\b|\band\b|\s)+$", re.I
)
XREF_HOPS = 8
XREF_WINDOW = 48

# 扫描前用空格遮盖其他规则负责的字面量，以保留原始偏移量。
CN_SECTION = (
    r"(?:第\s*\d+(?:\.\d+)*|\d+(?:\.\d+)+)"
    r"(?:\s*[-–—~～至到、，和及]\s*(?:第\s*)?\d+(?:\.\d+)*)*\s*[章节篇]"
)
MASKED = re.compile(
    r'`[^`]*`|\$\$.*?\$\$|\$[^$\n]*\$|\[[^\]]*\]\([^)]*\)|https?://[^\s，。；）]+|<a id="[^"]+"></a>|'
    + CN_SECTION,
    re.S,
)
# “### 12.3 D3.js Web Export” 中的 12.3 是标题编号。
HEADING_NUMBER = re.compile(r"^\s{0,3}#{1,6}\s+[\d.]*$")


def mask(text: str) -> str:
    """用空格遮盖代码、公式、链接和 URL，保留字符偏移量。"""
    return MASKED.sub(lambda m: " " * len(m.group(0)), text)


def introduces_cross_reference(text: str, start: int) -> bool:
    """判断从 `start` 开始的数值是否属于一串交叉引用。"""
    cursor = start
    for _ in range(XREF_HOPS):
        before = text[max(0, cursor - XREF_WINDOW) : cursor]
        if XREF.search(before):
            return True
        run = XREF_RUN.search(before)
        if run is None:
            return False
        cursor = max(0, cursor - XREF_WINDOW) + run.start()
    return False


def numerals(text: str):
    """逐一返回一个 Markdown 单元正文中手写的结果数值。"""
    masked = mask(text)
    for match in NUMERAL.finditer(masked):
        token = match.group(0).replace("％", "%").replace("−", "-")
        bare = token.rstrip("%").replace(",", "")
        if "." not in bare and not token.endswith("%"):
            continue  # 整数通常表示数量、年份或参数
        line_start = masked.rfind("\n", 0, match.start()) + 1
        if HEADING_NUMBER.match(masked[line_start : match.end()]):
            continue
        if (
            token[0].isdigit()
            and not token.endswith("%")
            and introduces_cross_reference(masked, match.start())
        ):
            continue
        yield token


def markdown_cells(src: str):
    """遍历 Jupytext percent 格式的 Markdown 单元，返回正文及是否带 results 标签。"""
    lines = src.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("# %% [markdown]"):
            tagged = "results" in lines[i]
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("# %%"):
                line = lines[i]
                body.append(line[1:].removeprefix(" ") if line.startswith("#") else "")
                i += 1
            yield "\n".join(body), tagged
        else:
            i += 1


def check_source(src: str) -> dict[str, int]:
    """统计每个数值在未标记的 Markdown 单元中出现的次数。"""
    found: dict[str, int] = {}
    for text, tagged in markdown_cells(src):
        if tagged:
            continue
        for token in numerals(text):
            found[token] = found.get(token, 0) + 1
    return found


def notebook_sources(roots: list[Path]) -> list[Path]:
    """查找所有配对 Notebook 的源文件。

    同一目录下存在已提交的同名 `.ipynb` 时，`.py` 才视为 Notebook 源文件，这样会排除 `tests/` 中包含示例字符串的夹具。显式指定的文件可直接检查，包括临时副本。扫描跳过隐藏目录，避免遍历 `.venv` 中数以万计的包文件。
    """
    out: list[Path] = []
    for root in roots:
        if root.is_file():
            out.append(root)
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            if path.with_suffix(".ipynb").exists():
                out.append(path)
    return out


def read_allowlist() -> dict[tuple[str, str], int]:
    """以 {(路径, 数值): 次数} 的形式读取已有记录。"""
    allowed: dict[tuple[str, str], int] = {}
    if not ALLOWLIST.exists():
        return allowed
    for line in ALLOWLIST.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        path, token, count = line.split("\t")
        allowed[(path, token)] = int(count)
    return allowed


SELFTEST_MUST_FIRE = [
    ("the mean validation IC is **+0.072** on the primary label", "+0.072"),
    ("Coverage is 76.0% of the keys the label file needs", "76.0%"),
    ("its probabilistic Sharpe p-value is 0.0107, so it survives", "0.0107"),
    ("the eight fold ICs run +0.018, -0.023 and +0.073 across folds", "+0.018"),
    ("验证集的均值为−0.023，覆盖率为76.0％。", "-0.023"),
    ("图 2.3 中的覆盖率为76.0％。", "76.0%"),
    ("参见第 3.4 节，验证集的 IC 达到0.072。", "0.072"),
]

SELFTEST_MUST_NOT_FIRE = [
    "**Book Reference**: Chapter 13, Section 13.5 (Modern transformer variants).",
    "the authoritative comparison is the walk-forward evaluation in Section 13.9.",
    "## Book reference Sections 19.4 (drawdowns and recovery), 19.7 (adaptive controls), "
    "and 19.8 (kill switches).",
    "**Chapter 8: Feature Engineering** **Section Reference**: 8.2 - Price-Derived Features",
    "### 12.3 D3.js Web Export",
    "the window is `LOOKBACK` long and the stride is `patch_len / 2`",
    "under exchangeability the intervals have at least $1-\\alpha$ marginal coverage",
    "see [the Vovk reference](https://example.org/vovk/2005.1) for the proof",
    "two LSTM layers with a hidden state of 64 and 50 Monte Carlo samples",
    "Table 13.5 reports the results this notebook produces.",
    "对应章节：第 13 章第 13.5 节（现代 Transformer 变体）。",
    "见第 13.5–13.7 节，以及图 19.4（回撤）、19.7 和 19.8。",
    "第 19.4 节（回撤与恢复）、19.7 节（自适应控制）以及 19.8 节。",
    "### 图 1.5 的输入数据",
    '位置见<a id="section-19.4"></a>和 `config_v2.0`。',
]


def selftest() -> int:
    failures = []
    for text, expected in SELFTEST_MUST_FIRE:
        got = list(numerals(text))
        if expected not in got:
            failures.append(f"应报告 {expected}：{text!r}（实际识别到 {got}）")
    for text in SELFTEST_MUST_NOT_FIRE:
        got = list(numerals(text))
        if got:
            failures.append(f"不应报告数值：{text!r}（实际识别到 {got}）")
    tagged = '# %% [markdown] tags=["results"]\n# The validation IC is +0.072.\n'
    if check_source(tagged):
        failures.append("带 results 标签的单元被误报")
    untagged = "# %% [markdown]\n# The validation IC is +0.072.\n"
    if not check_source(untagged):
        failures.append("未报告无 results 标签单元中的相同结果")
    compact = "# %% [markdown]\n#验证集覆盖率为76.0％。\n"
    if check_source(compact) != {"76.0%": 1}:
        failures.append("漏报了中文 Markdown 单元中的百分比")
    for failure in failures:
        print(failure)
    if failures:
        print(f"\n{len(failures)} 项自检失败")
        return 1
    print(
        f"自检通过：{len(SELFTEST_MUST_FIRE)} 项应报告、{len(SELFTEST_MUST_NOT_FIRE)} 项应豁免，"
        "results 标签和中文无空格写法均按预期处理。"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    repo = Path(__file__).resolve().parents[2]
    roots = [p.resolve() for p in args.paths] or [repo]
    allowed = read_allowlist()
    problems: list[str] = []
    seen: dict[tuple[str, str], int] = {}

    for path in notebook_sources(roots):
        try:
            found = check_source(path.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:  # 无法读取文件应报告错误
            print(f"无法读取 {path}：{exc}", file=sys.stderr)
            return 2
        try:  # 仓库内显示相对路径，仓库外保留绝对路径
            rel = str(path.resolve().relative_to(repo))
        except ValueError:
            rel = str(path)
        for token, count in sorted(found.items()):
            seen[(rel, token)] = count
            budget = allowed.get((rel, token), 0)
            if count > budget:
                problems.append(
                    f"{rel}：正文中出现 {token} 共 {count} 次，基线为 {budget} 次。"
                    "请按 N1/N2 将结果移入图、表或带 results 标签的单元。"
                )

    # 全库检查时也要报告已消失的记录，以便下调或删除基线。
    # 只检查指定文件时不作此判断，否则其他文件都会被误报为缺失。
    if roots == [repo]:
        for (rel, token), count in sorted(allowed.items()):
            if seen.get((rel, token), 0) < count:
                problems.append(
                    f"{ALLOWLIST.relative_to(repo)}：{rel} 的正文中 {token} 已少于 {count} 次，"
                    "请下调基线次数或删除该行。"
                )

    for problem in problems:
        print(problem)
    if problems:
        print(f"\n发现 {len(problems)} 处正文数值与基线不符")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
