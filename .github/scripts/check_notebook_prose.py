#!/usr/bin/env python3
"""A figure's title, description and prose must all describe the figure the cell draws.

A reader who cannot see a figure is handed its alt text instead. When that text names a
chart the cell never draws, that reader is not told less than a sighted one, they are
told something false, and nothing in the repository could see it: ruff, the formatter and
the notebook tests all read code, and a prose rewrite that swaps "heatmap" for "grouped
bars" changes no code at all.

Four shapes are reported:

- a figure title that interpolates a computed result, or runs past 75 characters (A9)
- alt text naming a chart type the cell does not draw
- bars described in groups where one Matplotlib bar call draws one series
- a horizontal bar's extent called its height
- generated prose that aggregates a series instead of reading a value the notebook bound (A11)

A11 runs against `.github/ci/figure-prose-recomputed.txt`, which lists the sites that exist
today. The fix binds a name before the `display()`, which is a code-cell change and costs a
re-execution, so the sites are listed rather than fixed and the list may only shrink: an
unlisted site fails, and so does a listed one that is no longer there.

What it does NOT decide is worth stating, because the boundary is deliberate and was
measured. `nasdaq100_microstructure/05_evaluation` called a twenty-bar `go.Bar` chart "a
histogram" whose within-family and cross-family pairs were "drawn separately", and the
cell neither bins nor separates. That shipped, and was found by reading rather than by
this rule, which stays silent on it on purpose: a discrete histogram IS drawn with bar
calls, so a bar call cannot refute the word "histogram", and the narrower claim about
separation is not decidable from the call at all. A rule that reported it would report
every honest discrete histogram in the repository with it. The reading half of the clause
belongs in the per-notebook review checklist; this file is the half a machine can settle.

Only chart-type claims are restricted to alt text. Markdown around a figure names other
figures constantly and without a deictic, so reading it as a claim about the cell beside
it reports a false positive per case study; alt text has one subject by construction. The
grouping and height rules apply to both, because both describe a structure rather than
name a chart, and the one shipped height error was in prose.

**This file is canonical for this rule.** `scripts/check_notebook_prose.py` in the agents
repository carries the same three checks as clause A10 of its larger prose sweep, whose
other rules are not gateable here: measured over this repository at `0c4b8253`, the whole
sweep reports 1,237 violations across 212 notebooks, 603 of them a single rule about
comment blocks inside code cells. Wiring that would red every open PR, which is a
stop-work order rather than a gate. A10 alone reports zero. Both copies are pinned by the
same cases - `--selftest` here, `tests/test_notebook_prose_checks.py` there - so an edit
to either is caught by its own tests; a case added to one side only is not, and that is
the accepted limit of keeping two copies.

Stdlib only, nothing imported or executed. `--selftest` proves each rule fires and does
not fire.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

UNRESOLVED = object()


# A9。图表标题。标题在坐标区上方以粗体显示，过长就会换行横跨图表；包含计算值的标题
# 则要求读者重新查看图表才能核实结果。标题应说明图表展示什么；数字留在坐标轴、图例和输出中，
# 解读放在图表周围的 Markdown 中（2026-09-09 作出此规定）。
#
# 规则位于 `.claude/skills/notebook-figures/SKILL.md`，其执行分为两部分：
# `check_notebook_conformance.py` 的 `fig-titles` 对标题*字面文本*检查数值，
# 此处 A9 检查插值和 75 字符上限。A9 过去只读取 `add_message_title`，
# 因此 Plotly 的 `update_layout(title=...)` 与 Matplotlib 的 `set_title` 从未被检查，
# 而两者几乎覆盖本书全部图表。匹配采用 AST 遍历而非正则表达式，
# 因为 `update_layout` 标题通常使用跨行隐式字符串拼接，`title=dict(text=...)` 又有嵌套。
TITLE_MAX_CHARS = 75
# Plotly 没有 `subtitle=`；项目惯用写法是在标题字符串内使用 `<br><sub>…</sub>`，
# 因此上限只适用于主标题，正如它只适用于 `add_message_title` 的第一个参数，而非其 `subtitle=`。
TITLE_SUBTITLE_SPLIT = re.compile(r"<br\s*/?>", re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
# 显示数字的格式说明：呈现类型或分组分隔符。先检查日期时间格式，
# 因为 `%Y-%m-%d` 以 `d` 结尾，否则会被理解为整数类型。
DATETIME_SPEC = re.compile(r"%[a-zA-Z]")
NUMERIC_SPEC = re.compile(r"[bdeEfFgGnoxX%]$|[,_]")
# 无论作用于什么对象都返回数字的调用与属性。有意排除 `min`、`max`、`median` 和 `quantile`：
# 它们是保持类型的选择操作，因此 `options["timestamp"].max()` 是日期。
# 将它们视为数值操作，曾在 `02_financial_data_universe/07_sp500_options_eda` 中
# 标出五个合法的 "as of {sample_date}" 标题。真正的数值插值带有格式说明，会优先检查。
NUMERIC_CALLS = frozenset(
    [
        "len",
        "sum",
        "round",
        "abs",
        "float",
        "int",
        "mean",
        "std",
        "var",
        "corr",
        "corrcoef",
        "count",
        "nunique",
        "cumsum",
        "prod",
        "sqrt",
        "log",
        "log10",
        "exp",
        "dot",
        "norm",
        "rank",
    ]
)
NUMERIC_ATTRS = frozenset({"height", "size", "shape", "ndim"})

# A11。生成的文字必须读取 Notebook 已绑定的值，而不能在 f-string 内聚合序列。
# `rules/notebook-standards.md` 要求每个显示的数字都等于刚计算出的数字；
# 插值中的聚合值按构造就是 f-string 产生的数字，因此对它作包含性检查不可能失败。
#
# 区分缺陷与格式化便利的关键，在于该值是否在其他位置存在。`f"{sharpe:.2f}"`
# 指向一个可以绘图、打印在表格中并由断言固定的值。`f"{returns.mean():.2f}"`
# 却产生一个 Notebook 其他位置都未保存的统计量，因此无法将上方图表与下方句子核对，
# 修改图表自身的计算只会改变其中一个，而不改变另一个。完整修复就是先将它绑定到名称。
#
# 此处只包括聚合。有意不包括算术运算：`impact * 10000` 仍是图中展示的同一数值，只是单位改为基点。
# 出于同样原因也不包括 `len()`；对用于绘图的列表计数不可能与其不一致。
AGGREGATING = frozenset(
    {
        "mean",
        "std",
        "var",
        "sum",
        "quantile",
        "median",
        "corr",
        "corrcoef",
        "prod",
        "cumsum",
        "cumprod",
        "skew",
        "kurt",
        "mode",
        "value_counts",
        "describe",
        "min",
        "max",
    }
)
# `min` 和 `max` 可以是聚合，同样的名称也用于两类非聚合操作。
# `max(abs(x), 1e-08)` 用于防止除零：两个位置参数是在标量之间选择，而非归约序列，
# 因此不存在可与句子上方图表不一致的序列。首个或末个时间戳则表示数据范围，
# 而非在数据上计算的结果；"covers 2019-01-02 through 2024-12-31" 是日期范围。
#
# 两者都不能按名称判断。名为 `max_dd_date` 的列可能存储浮点数，源代码无法确定，
# 因此子串规则会仅凭拼写就豁免统计量。应由格式说明判断：`%Y-%m-%d` 不能用于浮点数，
# `.2f` 不能用于日期时间。对本仓库的实测显示，格式说明检查仍会报告 34 个日期范围中的 4 个，
# 因为它们完全没有格式说明；相比之下，不加区分的报告规则会报出 32 个。
EXTREMA = frozenset({"min", "max"})
DATE_FORMAT = re.compile(r"%[aAbBcdHIjmMpSUwWxXyYZ]")

ARITHMETIC = (ast.Div, ast.Mult, ast.Sub, ast.Pow, ast.Mod, ast.FloorDiv)


def markdown_cells(src: str):
    """为每个 Jupytext percent Markdown 单元格依次返回 (line_offset, text, tagged_results)。"""
    lines = src.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("# %% [markdown]"):
            tagged = "results" in lines[i]
            start = i + 2
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("# %%"):
                line = lines[i]
                body.append(line[2:] if line.startswith("# ") else "")
                i += 1
            yield start, "\n".join(body), tagged
        else:
            i += 1


def code_cells(src: str):
    """为每个 Jupytext percent 代码单元格依次返回 (line_offset, [lines], tagged_results)。

    首个 `# %%` 之前的 YAML 前置信息不是单元格，予以跳过。
    """
    lines = src.splitlines()
    i = 0
    while i < len(lines) and not lines[i].startswith("# %%"):
        i += 1
    while i < len(lines):
        if lines[i].startswith("# %%") and "[markdown]" not in lines[i]:
            tagged = "results" in lines[i]
            start = i + 2
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("# %%"):
                body.append(lines[i])
                i += 1
            yield start, body, tagged
        else:
            i += 1


def dedent_cell(body: list[str]) -> str:
    """将单元格各行作为可解析源代码。单元格不会从代码块中间开始，因此按原样使用。"""
    return "\n".join(body)


def _cell_literals(tree: ast.AST) -> dict[str, ast.expr]:
    """在本单元格中恰好绑定一次、且所绑定对象的文本可知的名称。

    赋值两次，或在单元格任何位置被赋予其他内容的名称，都会被丢弃：
    继续追踪它会报告并非最终呈现给读者的文本。
    """
    bound: dict[str, ast.expr] = {}
    spoiled: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AugAssign):
            target, value = node.target, None
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        if target.id in bound or value is None:
            spoiled.add(target.id)
        else:
            bound[target.id] = value
    return {name: value for name, value in bound.items() if name not in spoiled}


def _literal_text(node: ast.expr, names: dict[str, ast.expr] | None = None) -> str | object:
    """字符串在源代码中的字面文本，将插值部分置空。

    无法从源代码读取文本时返回 ``UNRESOLVED``。拼接、对字面片段使用 ``str.join``、
    两个分支均为字面文本的条件表达式，以及同一单元格内只绑定一次的名称，都可解析。
    """
    names = names or {}
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else UNRESOLVED
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value
            for part in node.values
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _literal_text(node.left, names)
        right = _literal_text(node.right, names)
        if left is UNRESOLVED or right is UNRESOLVED:
            return UNRESOLVED
        return f"{left}{right}"
    if isinstance(node, ast.IfExp):
        # 两个分支会在不同运行中呈现给读者。检查它们拼接后的文本，
        # 就能让两者都遵守规则，而无须判断哪个分支会执行。
        body = _literal_text(node.body, names)
        orelse = _literal_text(node.orelse, names)
        if body is UNRESOLVED or orelse is UNRESOLVED:
            return UNRESOLVED
        return f"{body}\n{orelse}"
    if isinstance(node, ast.Name) and node.id in names:
        return _literal_text(names[node.id], names)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.List | ast.Tuple)
    ):
        separator = _literal_text(node.func.value, names)
        parts = [_literal_text(part, names) for part in node.args[0].elts]
        if separator is UNRESOLVED or any(part is UNRESOLVED for part in parts):
            return UNRESOLVED
        return str(separator).join(str(part) for part in parts)
    return UNRESOLVED


DRAWING_CALLS: dict[str, frozenset[str]] = {
    "bar": frozenset({"bar", "bar_vertical", "histogram"}),
    "barh": frozenset({"bar", "bar_horizontal", "histogram"}),
    "Bar": frozenset({"bar", "bar_vertical", "bar_horizontal", "histogram"}),
    "hist": frozenset({"histogram", "bar", "bar_vertical"}),
    "hist2d": frozenset({"histogram", "heatmap"}),
    "Histogram": frozenset({"histogram", "bar"}),
    "plot": frozenset({"line"}),
    "step": frozenset({"line"}),
    "stackplot": frozenset({"line", "area"}),
    "line": frozenset({"line"}),
    "fill_between": frozenset({"area", "line"}),
    "fill_betweenx": frozenset({"area", "line"}),
    "scatter": frozenset({"scatter"}),
    "Scatter": frozenset({"line", "scatter"}),
    "Scattergl": frozenset({"line", "scatter"}),
    "errorbar": frozenset({"line", "scatter"}),
    "hexbin": frozenset({"scatter", "heatmap"}),
    "imshow": frozenset({"heatmap"}),
    "matshow": frozenset({"heatmap"}),
    "pcolormesh": frozenset({"heatmap"}),
    "pcolor": frozenset({"heatmap"}),
    "Heatmap": frozenset({"heatmap"}),
    "contour": frozenset({"contour"}),
    "contourf": frozenset({"contour"}),
    "pie": frozenset({"pie"}),
    "Pie": frozenset({"pie"}),
    "boxplot": frozenset({"box"}),
    "Box": frozenset({"box"}),
    "bxp": frozenset({"box"}),
    "violinplot": frozenset({"violin"}),
    "Violin": frozenset({"violin"}),
    # Plotly Express 和 seaborn 以各自的名称绘制相同图表，`fig.add_*` 则是上方 trace 构造器的 Plotly 快捷形式。
    # 此处缺少名称，就会把单元格理解为未绘制任何内容，因此 `px.histogram` 和 `sns.histplot`
    # 都曾让原本正确的替代文本被报告为有问题。
    "histogram": frozenset({"histogram", "bar"}),
    "histplot": frozenset({"histogram", "bar"}),
    "displot": frozenset({"histogram", "bar"}),
    "countplot": frozenset({"bar"}),
    "barplot": frozenset({"bar"}),
    "lineplot": frozenset({"line"}),
    "kdeplot": frozenset({"line"}),
    "ecdfplot": frozenset({"line"}),
    "stairs": frozenset({"line"}),
    "area": frozenset({"area", "line"}),
    "scatterplot": frozenset({"scatter"}),
    "stripplot": frozenset({"scatter"}),
    "swarmplot": frozenset({"scatter"}),
    "regplot": frozenset({"scatter", "line"}),
    "lmplot": frozenset({"scatter", "line"}),
    "jointplot": frozenset({"scatter"}),
    "eventplot": frozenset({"scatter"}),
    "heatmap": frozenset({"heatmap"}),
    "density_heatmap": frozenset({"heatmap"}),
    "pcolorfast": frozenset({"heatmap"}),
    "boxenplot": frozenset({"box"}),
    "broken_barh": frozenset({"bar", "bar_horizontal"}),
    "add_bar": frozenset({"bar", "bar_vertical", "bar_horizontal"}),
    "add_scatter": frozenset({"line", "scatter"}),
    "add_heatmap": frozenset({"heatmap"}),
    "add_histogram": frozenset({"histogram", "bar"}),
    "add_box": frozenset({"box"}),
    "add_violin": frozenset({"violin"}),
    "add_pie": frozenset({"pie"}),
}
BAR_CALLS = frozenset(
    {
        "bar",
        "barh",
        "Bar",
        "hist",
        "Histogram",
        "histogram",
        "histplot",
        "barplot",
        "countplot",
        "add_bar",
        "add_histogram",
    }
)

# 指明图表结构的短语，以及单元格因此必须绘制的图表类型。只包括含义明确的短语：
# 单独的 "scatter" 既可能是动词，也可能指图表；"curve" 会出现在 "equity curve" 中，
# "bars" 会出现在 "error bars" 和 "colour bar" 中，因此下方对这些情况要么写完整，要么排除。
LAYOUT_CLAIMS: list[tuple[str, str]] = [
    (r"(?<!error[- ])(?<!colour[- ])(?<!color[- ])(?<!tool)\bbar chart\b", "bar"),
    (r"\bgrouped bars?\b|\bclustered bars?\b|\bgroups? of bars\b", "bar"),
    (r"\bheat ?maps?\b", "heatmap"),
    (r"\bscatter ?plots?\b|\bscatter chart\b|\bscatter of\b", "scatter"),
    (r"\bhistograms?\b", "histogram"),
    (r"\bpie chart\b", "pie"),
    (r"\bbox ?plots?\b", "box"),
    (r"\bviolin plots?\b", "violin"),
    (r"\bline charts?\b|\bline plots?\b", "line"),
    (r"\bstacked areas?\b|\barea chart\b", "area"),
    (r"\bcontour (?:plot|lines)\b", "contour"),
]
LAYOUT_CLAIMS_COMPILED = [(re.compile(p, re.I), kind) for p, kind in LAYOUT_CLAIMS]
# "a vertical bar marks the median" 和 "one horizontal bar per contract" 并非在描述柱状图：
# 前者是 `ax.scatter(marker="|")`，后者是绘成甘特条的粗 `go.Scatter` 线，
# 两者都与读者实际看到的一致。因此不能仅凭方向检查：语料中五项方向问题有三项其实是在准确描述标记。
# 所以只检查上方的图表类型，以及只在确实绘制了 `barh` 时才触发的 `barh` 高度规则。

# 声称条形分组排列，要求坐标区中有不止一组条形序列。若数据框已归约为每类一行，
# 一次 `ax.barh` 调用只会为每类绘制一个条形，句子承诺的组内比较根本不在该坐标区中。
GROUPING_CLAIM = re.compile(
    r"\bgrouped bars?\b|\bclustered bars?\b|\bgroups? of bars\b|\bwithin (?:a|each) group\b",
    re.I,
)
# `barh` 绘制的条形体现的是长度，而非高度。区分两者并非咬文嚼字：
# 这是该句原本为另一幅图撰写的迹象。
HEIGHT_CLAIM = re.compile(r"\bheights?\b", re.I)

# 指向另一幅图的句子并不是在描述当前图。"the heatmap below
# reports every allocator per case study" 可以是 `barh` 单元格旁正确的说明；
# 若将其理解为对该坐标区的陈述，检查器就会迫使作者为它寻找豁免。
# 因此逐句匹配陈述；带有以下任一指代的句子，不算对本单元格所绘图表的陈述。
ELSEWHERE = re.compile(
    r"\b(?:below|above|earlier|later|next|previous|preceding|following|elsewhere)\b", re.I
)
SENTENCE_SPLIT = re.compile(r"(?<=[.;:!?])\s+|\n{2,}")


def _claim_sentences(text: str) -> list[str]:
    """*text* 中描述当前图表的句子。"""
    return [s for s in SENTENCE_SPLIT.split(text) if s and not ELSEWHERE.search(s)]


def _is_matplotlib_bar(node: ast.Call) -> bool:
    """`bar`/`barh` 属于 Matplotlib 时返回 True，此时名称本身就决定方向。"""
    if any(kw.arg == "orientation" for kw in node.keywords):
        return False
    receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
    while isinstance(receiver, (ast.Attribute, ast.Subscript, ast.Call)):
        receiver = getattr(receiver, "value", None) or getattr(receiver, "func", None)
    return not (isinstance(receiver, ast.Name) and receiver.id in ("px", "go", "plotly", "pl"))


def _drawn_kinds(tree: ast.AST) -> tuple[set[str], set[str], int, bool]:
    """`(kinds drawn, drawing call names, bar-family call count, a bar call sits in a loop)`。"""
    kinds: set[str] = set()
    names: set[str] = set()
    bars = 0
    looped = False
    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While, ast.comprehension))]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in DRAWING_CALLS:
            continue
        given = DRAWING_CALLS[name]
        if name in ("bar", "barh") and not _is_matplotlib_bar(node):
            given = frozenset({"bar", "bar_vertical", "bar_horizontal"})
        kinds |= given
        names.add(name)
        if name in BAR_CALLS:
            bars += 1
            # 能自行分组的条形绘图调用，不能作为只有一组序列的证据：
            # `px.bar(..., color=..., barmode="group")` 和 `sns.barplot(..., hue=...)`
            # 都能通过一次调用绘制分组图，`bottom=`/`left=` 则用于堆叠。
            # 只有普通 Matplotlib `ax.bar`/`ax.barh` 写一次就代表一组序列。
            # `color=` 在 Plotly Express 和 seaborn 中用于分组，在 Matplotlib 中却是逐条形颜色列表；
            # Matplotlib 通过 `bottom=`/`left=` 堆叠。
            stacked = {kw.arg for kw in node.keywords} & {"bottom", "left"}
            if (
                not _is_matplotlib_bar(node)
                or stacked
                or any(node in ast.walk(loop) for loop in loops)
            ):
                looped = True
    return kinds, names, bars, looped


# 图表不总是在一个单元格中构建。每个案例研究第 05 阶段评估 Notebook 都采用这样的形式：
# 一个单元格中执行 `make_subplots`，接下来三个单元格执行 `fig.add_trace`，最后执行 `show_plotly_with_alt`。
# 若只读取替代文本所在单元格，就会报告文本声称存在条形却没有相应调用，
# 而条形实际位于上方两个单元格。因此，沿连续代码单元格向前累积图表类型，
# 直到并包含构建图表的那个单元格。
FIGURE_CONSTRUCTORS = frozenset({"subplots", "subplot_mosaic", "figure", "Figure", "make_subplots"})
MAX_CELLS_BACK = 8


def _constructs_a_figure(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in FIGURE_CONSTRUCTORS:
                return True
    return False


def _alt_strings(tree: ast.AST, literals: dict[str, ast.expr]) -> list[str]:
    """单元格通过 `show_with_alt` 和 `show_plotly_with_alt` 提供给读者的每条替代文本。"""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in ("show_with_alt", "show_plotly_with_alt"):
            continue
        candidates = list(node.args[1:2])
        candidates += [kw.value for kw in node.keywords if kw.arg == "alt"]
        for candidate in candidates:
            text = _literal_text(candidate, literals)
            if isinstance(text, str):
                out.append(text)
    return out


DECLARED_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")

AXIS_SETTERS = frozenset(
    {"update_xaxes", "update_yaxes", "update_zaxes", "update_annotations", "update_coloraxes"}
)
NOT_FIGURES = frozenset({"legend", "add_node", "set", "dict", "SearchResult", "Indicator"})
# Plotly Express 构造器和仓库自身的绘图辅助函数，通过 `title=` 接收陈述。
FIGURE_CALLS = frozenset({"update_layout", "Layout", "Figure", "figure"})


def title_nodes(tree: ast.AST):
    """为每个图表标题或副标题依次返回 `(node, kind)`，无论通过何种机制设置。

    `kind` 为 `"title"` 或 `"subtitle"`。两者都是陈述，都不得插入计算值；
    但只有标题受字符数上限约束，因为副标题按设计就是第二行。
    `cme_futures/04` 曾在已呈现的副标题中给出错误的 HAC 带宽，而没有任何检查读取它。

    机制包括：`add_message_title(ax, claim, subtitle=…)`、Matplotlib 的 `set_title`/`suptitle`、
    图级调用中的 `title=`/`title_text=`，以及布局字典字面量中的 `"title"` 键。
    """
    seen: set[int] = set()

    def emit(node, kind):
        if node is not None and id(node) not in seen:
            seen.add(id(node))
            return [(node, kind)]
        return []

    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            fn = n.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in AXIS_SETTERS or name in NOT_FIGURES:
                continue
            if name in ("set_title", "suptitle") and n.args:
                yield from emit(n.args[0], "title")
            elif name == "add_message_title" and len(n.args) >= 2:
                yield from emit(n.args[1], "title")
            for kw in n.keywords:
                if (
                    kw.arg == "title"
                    or kw.arg == "title_text"
                    and (name in FIGURE_CALLS or name.startswith("plot_"))
                ):
                    yield from emit(kw.value, "title")
                elif kw.arg == "subtitle":
                    yield from emit(kw.value, "subtitle")
        elif isinstance(n, ast.Dict):
            for key, value in zip(n.keys, n.values):
                if isinstance(key, ast.Constant) and key.value == "title":
                    yield from emit(value, "title")


def title_text(node: ast.AST) -> tuple[str | None, list[tuple[ast.AST, str]]]:
    """为标题节点返回（字面文本，[(插值表达式, 格式说明)]）。

    若标题不是在原地构建的字符串，而是变量或函数调用，则返回 `None`，此时没有可测量的文本。
    先展开 `title=dict(text=…)`；相邻字符串字面量会拼接，较长的 Plotly 标题就是这样书写的。
    """
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "dict":
        for kw in node.keywords:
            if kw.arg == "text":
                return title_text(kw.value)
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == "text":
                return title_text(value)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, []
    if isinstance(node, ast.JoinedStr):
        text, fields = "", []
        for part in node.values:
            if isinstance(part, ast.Constant):
                text += str(part.value)
            elif isinstance(part, ast.FormattedValue):
                spec = ""
                if isinstance(part.format_spec, ast.JoinedStr):
                    spec = "".join(
                        c.value for c in part.format_spec.values if isinstance(c, ast.Constant)
                    )
                fields.append((part.value, spec))
                text += ast.unparse(part.value)
        return text, fields
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, left_fields = title_text(node.left)
        right, right_fields = title_text(node.right)
        if left is None or right is None:
            return None, []
        return left + right, left_fields + right_fields
    return None, []


def declared_names(tree: ast.AST, src: str) -> set[str]:
    """保存已声明配置、因而允许被标题插入的名称。

    包括全大写常量，以及 Papermill 的 `parameters` 单元格绑定的所有名称。
    `N_SIMS = 1000` 使 `f"Bias by scenario ({N_SIMS:,} Monte Carlo draws)"` 合法，
    因此先检查此项，再检查格式说明：规则关心引用的是哪个值，而非如何显示它。
    """
    declared = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and DECLARED_NAME.match(n.id)
    }
    return declared | parameter_cell_names(src)


def numeric_names(tree: ast.AST, declared: set[str]) -> set[str]:
    """Notebook 将自身代码计算出的数字绑定到的名称。

    这区分了 `f"{ratio}x as wide"` 与 `f"{top_symbol} order flow"`：
    前者即使没有格式说明也被禁止，后者插入的却是绘制哪条序列，而非计算结果。
    只计入右侧明确为算术表达式的情况；绑定到下标取值或未知调用的名称保持不动，
    因为标的代码、日期和 bar 类型都通过这种方式从数据中选出。
    """

    def numeric(node) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ARITHMETIC):
                return True
            return isinstance(node.op, ast.Add) and (numeric(node.left) or numeric(node.right))
        if isinstance(node, ast.UnaryOp):
            return numeric(node.operand)
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            return name in NUMERIC_CALLS
        if isinstance(node, ast.Attribute):
            return node.attr in NUMERIC_ATTRS
        if isinstance(node, ast.Subscript):
            return numeric(node.value)
        return False

    found = set()
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign) and numeric(node.value):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None and numeric(node.value):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                found.add(target.id)
    return found - declared


def parameter_cell_names(src: str) -> set[str]:
    """Papermill 的 `parameters` 单元格中绑定的名称，它们属于已声明配置。"""
    lines = src.splitlines()
    names: set[str] = set()
    for i, line in enumerate(lines):
        if not (line.startswith("# %%") and "parameters" in line):
            continue
        body = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith("# %%"):
            body.append(lines[j])
            j += 1
        try:
            cell = ast.parse("\n".join(body))
        except SyntaxError:
            continue
        names |= {
            n.id for n in ast.walk(cell) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
    return names


def check_titles(path: Path, src: str) -> list[str]:
    """对每种标题设置机制应用 A9：不插入计算结果，且限制在 75 字符内。"""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"{path}: source does not parse, so figure titles were not checked: {exc}"]
    declared = declared_names(tree, src)
    computed = numeric_names(tree, declared)
    problems = []
    for node, kind in title_nodes(tree):
        text, fields = title_text(node)
        if text is None:
            continue
        for expr, spec in fields:
            # N4 允许引用配置声明的值。只基于已声明名称的算术表达式仍属于声明量：
            # `4 * DECISION_CYCLE` 与 `DECISION_CYCLE` 所表达的内容完全相同，只有配置变化时才变化，
            # 因此适用同一例外。若无此处理，语料中四个第 03 阶段副标题会被报告为包含计算值，
            # 每个都要让审查者额外裁决一次。
            if _names_all_declared(expr, declared):
                continue
            if DATETIME_SPEC.search(spec):
                continue
            if NUMERIC_SPEC.search(spec):
                why = f"a numeric format spec ({spec!r})"
            elif isinstance(expr, ast.Name) and expr.id in computed:
                why = "a name the notebook binds to a computed number"
            elif not isinstance(
                expr, (ast.Name, ast.Attribute, ast.Subscript)
            ) and _is_numeric_expr(expr):
                why = "an arithmetic expression"
            else:
                continue
            problems.append(
                f"{path}:{node.lineno}: figure {kind} interpolates a computed value "
                f"({ast.unparse(expr)!r}, {why}); the {kind} says what the figure shows, "
                f"the number stays in the chart"
            )
        # 副标题按设计就是第二行，因此字符上限只约束标题。
        if kind != "title":
            continue
        head = TITLE_SUBTITLE_SPLIT.split(text)[0]
        plain = " ".join(HTML_TAG.sub("", head).split())
        if len(plain) > TITLE_MAX_CHARS:
            problems.append(
                f"{path}:{node.lineno}: figure title is {len(plain)} chars "
                f"(max {TITLE_MAX_CHARS}); it wraps across the plot"
            )
    return problems


def _names_all_declared(node: ast.AST, declared: set[str]) -> bool:
    """`node` 只读取已声明配置时返回 True，此时适用 N4 的例外。

    单独的已声明名称符合条件，完全由已声明名称和字面量构成的算术表达式也符合。
    调用、下标取值或属性访问不符合：`len(cols)` 和 `summary["n"]` 会越过配置，
    访问 Notebook 计算得到的内容。
    """
    if isinstance(node, ast.Name):
        return node.id in declared
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float))
    if isinstance(node, ast.BinOp):
        return _names_all_declared(node.left, declared) and _names_all_declared(
            node.right, declared
        )
    if isinstance(node, ast.UnaryOp):
        return _names_all_declared(node.operand, declared)
    return False


def _is_numeric_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ARITHMETIC)
    if isinstance(node, ast.Call):
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        return name in NUMERIC_CALLS
    return False


def _is_name(node: ast.expr, name: str) -> bool:
    """`display(...)` 与 `IPython.display.display(...)` 是同一个调用。"""
    return (isinstance(node, ast.Name) and node.id == name) or (
        isinstance(node, ast.Attribute) and node.attr == name
    )


def _format_spec_text(node: ast.FormattedValue) -> str:
    """插值格式说明中的字面文本，或 ""。

    格式说明自身也可以插值（`f"{x:.{digits}f}"`）；此处只能读取其中的字面部分，
    但这已足以区分 strftime 格式说明与数字格式说明。
    """
    if node.format_spec is None:
        return ""
    return "".join(
        part.value
        for part in node.format_spec.values
        if isinstance(part, ast.Constant) and isinstance(part.value, str)
    )


def generated_markdown_values(src: str):
    """为插入 `display(Markdown(...))` 的每个值依次返回 (line, expr, format_spec)。

    同时携带格式说明，因为对 `min`/`max` 而言，它是区分统计量与日期范围的证据；
    该信息只在这里的 `FormattedValue` 上可用，等调用者拿到表达式时就已丢失。
    """
    for offset, body, _tagged in code_cells(src):
        try:
            tree = ast.parse(dedent_cell(body))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _is_name(node.func, "display")):
                continue
            for arg in node.args:
                if not (isinstance(arg, ast.Call) and _is_name(arg.func, "Markdown")):
                    continue
                for value in arg.args:
                    for sub in ast.walk(value):
                        if isinstance(sub, ast.FormattedValue):
                            yield offset + node.lineno - 1, sub.value, _format_spec_text(sub)


def _reads_a_datetime(expr: ast.AST) -> bool:
    """`expr` 是否通过 pandas 或 Polars 的日期时间访问器取值。

    本仓库使用 `.date()` 和 `.dt.` 两种写法。两者都能说明值是时间戳，
    无须检查器根据列名猜测。
    """
    return any(
        isinstance(node, ast.Attribute) and node.attr in ("date", "dt") for node in ast.walk(expr)
    )


def aggregating_calls(expr: ast.AST, format_spec: str = "") -> list[str]:
    """按源代码顺序返回 `expr` 执行的不同聚合操作，或空列表。

    返回不同操作，而非每次调用一项，因为两个均值之比只涉及一个句子和一处修复，
    报告两次会让人以为有两处问题。
    """
    temporal = bool(DATE_FORMAT.search(format_spec)) or _reads_a_datetime(expr)
    found: list[str] = []
    for node in ast.walk(expr):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in AGGREGATING or name in found:
            continue
        if name in EXTREMA and (temporal or len(node.args) >= 2):
            continue
        found.append(name)
    return found


def recomputed_sites(path: Path, src: str) -> list[tuple[str, str]]:
    """A11：每个在生成时执行聚合、而非读取已绑定值的句子。

    返回 (key, message)。键是反解析出的表达式，而非行号，
    因为下方的允许列表必须能适应 Notebook 重新执行和单元格移动。
    """
    out: list[tuple[str, str]] = []
    for line, expr, format_spec in generated_markdown_values(src):
        names = aggregating_calls(expr, format_spec)
        if not names:
            continue
        calls = ", ".join(repr(n) for n in names)
        out.append(
            (
                ast.unparse(expr),
                f"{path}:{line}: generated prose aggregates rather than reads a value: "
                f"{ast.unparse(expr)!r} calls {calls} inside the f-string, so nothing above "
                f"it holds the number the reader is shown; bind it first",
            )
        )
    return out


def check_source(path: Path, src: str) -> list[str]:
    """本仓库检查的两项条款：A9 图表标题、A10 图表描述。"""
    return check_titles(path, src) + check_layout_claims(path, src)


def check_layout_claims(path: Path, src: str) -> list[str]:
    """对图表布局的描述必须与构建图表的调用一致。"""
    marks = [
        (offset, body, kind)
        for offset, body, kind in (
            *[(o, b, "code") for o, b, _ in code_cells(src)],
            *[(o, t, "markdown") for o, t, _ in markdown_cells(src)],
        )
    ]
    marks.sort(key=lambda m: m[0])
    problems = []
    for index, (offset, body, kind) in enumerate(marks):
        if kind != "code":
            continue
        try:
            tree = ast.parse(dedent_cell(body))
        except SyntaxError:
            continue
        drawn, called, bars, looped = _drawn_kinds(tree)
        # 只从确有绘图调用的单元格向前扩展。若单元格的图表由辅助函数返回，
        # 此处看不到任何绘图操作；从它向前追溯，会把替代文本关联到碰巧位于前面的那幅图。
        if drawn and not _constructs_a_figure(tree):
            back = index - 1
            steps = 0
            while back >= 0 and steps < MAX_CELLS_BACK:
                if marks[back][2] == "code":
                    try:
                        earlier = ast.parse(dedent_cell(marks[back][1]))
                    except SyntaxError:
                        break
                    more_drawn, more_called, more_bars, more_looped = _drawn_kinds(earlier)
                    drawn |= more_drawn
                    called |= more_called
                    bars += more_bars
                    looped = looped or more_looped
                    steps += 1
                    if _constructs_a_figure(earlier):
                        break
                back -= 1
        if not drawn:
            continue
        literals = _cell_literals(tree)
        # 将替代文本字符串作为单元格自身的文本检查。两侧 Markdown 则是读者理解同一图表时阅读的说明。
        # 检查两侧，是因为 "Reading the chart" 写在图下方和上方同样常见。
        sources = [(offset, "alt text", text) for text in _alt_strings(tree, literals)]
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(marks) and marks[neighbour][2] == "markdown":
                sources.append((marks[neighbour][0], "prose", marks[neighbour][1]))
        for line, where, text in sources:
            seen: set[str] = set()
            for sentence in _claim_sentences(text):
                for pattern, required in LAYOUT_CLAIMS_COMPILED:
                    match = pattern.search(sentence)
                    # 只有替代文本必须说对图表类型。图表周围的 Markdown 经常提及其他图表，而且不带指代词：
                    # `cme_futures/06_linear` 在一个 `go.Scatter` 单元格上方写着
                    # "The bar chart mixes three estimators"，指的是两小节之前的柱状图。
                    # 若检查器将这些文字视为对旁边单元格的陈述，就会为每个案例研究产生一次误报。
                    # 替代文本没有这种第二个描述对象：它是为看不到图表的读者提供的单幅图描述。
                    if where != "alt text":
                        continue
                    if not match or required in drawn or required in seen:
                        continue
                    seen.add(required)
                    problems.append(
                        f"{path}:{line}: figure {where} claims {match.group(0)!r}, and the "
                        f"cell draws {', '.join(sorted(called))} - no {required}"
                    )
                if (
                    GROUPING_CLAIM.search(sentence)
                    and "bar" in drawn
                    and bars < 2
                    and not looped
                    and "grouping" not in seen
                ):
                    seen.add("grouping")
                    problems.append(
                        f"{path}:{line}: figure {where} describes bars in groups, and the cell "
                        f"makes one bar call over one series, so there is no within-group "
                        f"comparison"
                    )
                # 只在图表完全由条形构成时检查。`factor_zoo_validation` 将 `errorbar` 面板与 `barh` 面板并列，
                # 并说标记位于 "at slightly offset heights"，这描述的是标记在共享坐标轴上的位置，因而正确。
                if (
                    HEIGHT_CLAIM.search(sentence)
                    and "bar_horizontal" in drawn
                    and "bar_vertical" not in drawn
                    and not (drawn - {"bar", "bar_horizontal", "histogram"})
                    and "height" not in seen
                ):
                    seen.add("height")
                    problems.append(
                        f"{path}:{line}: figure {where} calls a horizontal bar's extent its "
                        f"height; `barh` bars have a length"
                    )
    return problems


# The violating halves below are `20_strategy_synthesis/05_portfolio_allocation.py` at
# `7567504a~1`, and the conforming halves the same cells at `7567504a`, where the instances
# an audit measured were corrected by hand. That two-sided pair is what the
# rule was calibrated against: five successive narrowings were tried to kill the false
# positives below, and two of them silently killed detection as well. The cases that must
# report ZERO are therefore the valuable half of this list. Each is a real sentence from this
# repository that an earlier form of the rule reported and should not have, so widening a
# waiver to "fix" a future false positive has to keep all of them at zero to be a fix at all.
HEATMAP_CELL = (
    "# %%\n"
    "im = ax.imshow(matrix, cmap=cmap, aspect='auto')\n"
    "fig.colorbar(im, ax=ax, label='Sharpe Ratio', shrink=0.8)\n"
    "show_with_alt(\n"
    "    fig,\n"
    "    {alt!r},\n"
    ")\n"
)
GROUPED_BARS_ALT = (
    "Grouped bars comparing the Sharpe of each of the most common allocators within each "
    "case study, so the height differences within a group show how much the allocator "
    "choice moved the result."
)
HEATMAP_ALT = (
    "Heatmap with one row per case study and one column per allocator, each cell annotated "
    "with that pair's Sharpe and coloured red through green over the range minus one to one."
)
BARH_CELL = (
    "# %%\n"
    "bars = ax.barh(\n"
    "    best_data['display_name'],\n"
    "    best_data['sharpe'],\n"
    "    color=[colors_map.get(a, 'steelblue') for a in best_data['allocator']],\n"
    ")\n"
    "show_with_alt(fig, 'One horizontal bar per case study.')\n"
)
GROUPED_PROSE = (
    "# %% [markdown]\n"
    "# **Reading the chart**: one group of bars per case study, one bar per allocator, all on\n"
    "# a shared Sharpe axis. The height differences within a group are what the allocator\n"
    "# choice is worth for that case study.\n"
)
DESCRIPTIVE_PROSE = (
    "# %% [markdown]\n"
    "# **Reading the chart**: one horizontal bar per case study, whose length is the Sharpe of\n"
    "# that case study's best allocator. Because each bar is already a maximum over\n"
    "# allocators, the heatmap below is where the within-case comparison is read.\n"
)

# Each case is (label, source, findings expected, phrases every finding set must contain).
# The phrases matter as much as the count: a case expecting two findings is satisfied by two
# grouping hits unless the height message is named, and the two rules fire on the same cell.
# A9 selftest material. The four below are drawn from the corrections
# the A9 title-mechanism sweep made: an interpolated Sharpe in a title
# (`sp500_equity_option_analytics/19_holdout_backtest`), a 106-character title that wrapped
# across the plot (`etfs/09_dl_lstm`), and the two shapes that must stay silent - N4's
# carve-out for a value the configuration declares, and a date, which reads as an integer
# format to any rule that does not test the datetime spec first.
A9_COMPUTED_TITLE = (
    "# %%\n"
    "sharpe = returns.mean() / returns.std()\n"
    "fig.update_layout(title=f'Holdout equity curve, Sharpe {sharpe:.2f}')\n"
)
A9_LONG_TITLE = (
    "# %%\n"
    "fig.update_layout(title='Peak-checkpoint cross-sectional information coefficient on the "
    "validation split for every configured model family')\n"
)
A9_DECLARED_TITLE = (
    "# %%\n"
    "DECISION_CYCLE = 15\n"
    "fig.update_layout(title=f'Forward returns over {4 * DECISION_CYCLE} minutes')\n"
)
A9_DATE_TITLE = (
    "# %%\n"
    "sample_date = options['timestamp'].max()\n"
    "fig.update_layout(title=f'Implied volatility surface as of {sample_date:%Y-%m-%d}')\n"
)

CASES: list[tuple[str, str, int, tuple[str, ...]]] = [
    (
        "a figure title interpolating a Sharpe the same cell computed",
        A9_COMPUTED_TITLE,
        1,
        ("interpolates a computed value", "the number stays in the chart"),
    ),
    (
        "a figure title past the 75-character ceiling",
        A9_LONG_TITLE,
        1,
        ("it wraps across the plot",),
    ),
    (
        "a figure title naming a quantity the configuration declares",
        A9_DECLARED_TITLE,
        0,
        (),
    ),
    (
        "a figure title carrying a date, whose format spec ends in an integer type",
        A9_DATE_TITLE,
        0,
        (),
    ),
    (
        "alt text naming a chart the cell never draws",
        HEATMAP_CELL.format(alt=GROUPED_BARS_ALT),
        1,
        ("claims 'Grouped bars'", "no bar"),
    ),
    (
        "alt text naming the chart the cell does draw",
        HEATMAP_CELL.format(alt=HEATMAP_ALT),
        0,
        (),
    ),
    (
        "bars described in groups, and the height of a horizontal bar, over one `barh` call",
        BARH_CELL + GROUPED_PROSE,
        2,
        ("describes bars in groups", "its height"),
    ),
    (
        "the corrected prose for that same cell reports neither",
        BARH_CELL + DESCRIPTIVE_PROSE,
        0,
        (),
    ),
    (
        "Plotly Express groups within one call, so its grouped-bars alt text is honest",
        "# %%\n"
        "fig = px.bar(weights_long, x='symbol', y='Weight', color='Portfolio', barmode='group')\n"
        "show_with_alt(fig, 'Grouped bars of portfolio weight per ETF for the five "
        "allocations.')\n",
        0,
        (),
    ),
    (
        "a stacked Matplotlib bar is not one series",
        "# %%\n"
        "ax.bar(x, lower, color=COLORS['blue'])\n"
        "ax.bar(x, upper, bottom=lower, color=COLORS['amber'])\n"
        "show_with_alt(fig, 'Grouped bars with one group per sector.')\n",
        0,
        (),
    ),
    (
        "markers really do sit at offset heights where a figure is not only bars",
        "# %%\n"
        "axes[0].errorbar(naive, rows, xerr=naive_se, fmt='o')\n"
        "axes[1].barh(rows, counts, color=COLORS['blue'])\n"
        "show_with_alt(fig, 'The left panel plots each factor twice at slightly offset "
        "heights; the right panel is a horizontal bar chart of the control counts.')\n",
        0,
        (),
    ),
    (
        "a sentence pointing at another figure is not a claim about this one",
        "# %%\n"
        "ax.barh(rows, values)\n"
        "show_with_alt(fig, 'One bar per case study. The heatmap below reports every "
        "allocator per case study.')\n",
        0,
        (),
    ),
    (
        "markdown naming another figure's chart type is not held to this cell",
        "# %% [markdown]\n"
        "# The bar chart mixes three estimators. Tracing IC across the Ridge penalty alone\n"
        "# isolates the effect of shrinkage.\n"
        "# %%\n"
        "fig_alpha.add_trace(go.Scatter(x=alphas, y=ics, mode='lines'))\n"
        "show_with_alt(fig_alpha, 'One line per label over the Ridge penalty.')\n",
        0,
        (),
    ),
    (
        "an error-bar chart is not a bar chart claim",
        "# %%\n"
        "ax.errorbar(features, ic_mean, yerr=ic_std, fmt='o')\n"
        "show_with_alt(fig, 'An error-bar chart with the eight selected features along the "
        "horizontal axis.')\n",
        0,
        (),
    ),
    (
        "bars satisfy a histogram claim, because a discrete histogram is drawn with bars",
        "# %%\n"
        "fig.add_trace(go.Bar(x=counts['bar_count'], y=counts['len']))\n"
        "show_with_alt(fig, 'A histogram of how many hourly bars each daily session "
        "contains.')\n",
        0,
        (),
    ),
    (
        "a figure built across cells is read back to its constructor",
        "# %%\n"
        "fig = make_subplots(rows=1, cols=2)\n"
        "fig.add_trace(go.Bar(x=ic, y=names, orientation='h'), row=1, col=1)\n"
        "# %%\n"
        "fig.add_trace(go.Scatter(x=naive, y=hac, mode='markers'), row=1, col=2)\n"
        "show_with_alt(fig, 'Two panels. On the left, a horizontal bar chart of the average "
        "daily rank IC. On the right, a scatter plot of the two t-statistics.')\n",
        0,
        (),
    ),
    (
        "a cell that draws nothing does not borrow the previous figure's kinds",
        "# %%\n"
        "ax.plot(dates, values)\n"
        "# %%\n"
        "fig = plot_characteristic_coverage(panel)\n"
        "show_with_alt(fig, 'Histogram of the number of characteristics reported per firm.')\n",
        0,
        (),
    ),
    (
        "A11 generated prose that aggregates instead of reading a bound value",
        "# %%\ndisplay(Markdown(f'The strategy earns {returns.mean() * 252:.2%} a year.'))\n",
        1,
        ("aggregates rather than reads a value",),
    ),
    (
        "A11 a value bound before the display is what the rule asks for",
        "# %%\n"
        "annual = returns.mean() * 252\n"
        "ax.axhline(annual)\n"
        "display(Markdown(f'The strategy earns {annual:.2%} a year.'))\n",
        0,
        (),
    ),
    (
        "A11 a two-argument max is a clamp, not a statistic",
        "# %%\ndisplay(Markdown(f'Scaled by {value / max(denominator, 1e-08):.2f}.'))\n",
        0,
        (),
    ),
    (
        "A11 a first and last timestamp is the extent of the data, not a result",
        "# %%\ndisplay(Markdown(f'Covers {idx.min():%Y-%m-%d} through {idx.max():%Y-%m-%d}.'))\n",
        0,
        (),
    ),
]


def selftest() -> int:
    """每条规则都必须证明既能触发，也能不触发。
    只有未命中证据的检查无法失败，因而什么也证明不了。"""
    failures = 0
    for label, src, expected, must_say in CASES:
        path = Path("<selftest>")
        got = check_source(path, src) + [m for _, m in recomputed_sites(path, src)]
        missing = [phrase for phrase in must_say if not any(phrase in g for g in got)]
        if len(got) != expected or missing:
            failures += 1
            if len(got) != expected:
                print(f"FAIL {label}: expected {expected} finding(s), got {len(got)}")
            for phrase in missing:
                print(f"FAIL {label}: no finding says {phrase!r}")
            for problem in got:
                print(f"      {problem}")
        else:
            print(f"ok   {label}")
    fired = sum(1 for _, _, n, _ in CASES if n)
    clean = len(CASES) - fired
    print(f"\n{len(CASES)} cases: {fired} that must fire, {clean} that must not, {failures} failed")
    return 1 if failures else 0


def notebook_sources(roots: list[Path]) -> list[Path]:
    """每个配对 Notebook 的源文件，仅此而已。

    Notebook 源文件是旁边有已提交 `.ipynb` 的 `.py`。显式指定的文件按给定路径处理，
    因此临时副本仍可直接检查。

    仅有 `# %%` 标记并不足够，区别也并非只是形式。`tests/` 下十个文件把 Notebook 源码
    放在字符串测试夹具中，其中三个包含有意写错、供测试捕捉的替代文本。
    按标记过滤会将它们当作 Notebook 交给本检查器；后续新增的夹具也会因有意错误描述图表而使检查失败。
    对本仓库的实测是：495 个文件匹配标记，484 个有配对 `.ipynb`，
    其余 11 个是十个测试文件和 `sync_notebooks.py`。没有漏掉任何 Notebook，
    包括三个有 `.ipynb` 却没有 Jupytext header 的文件，因此判断依据是配对文件，而非 header。

    跳过点开头的目录：仅 `.venv` 就有数万个文件，其中没有一个是 Notebook。
    早期检查器指向含有此目录的检出目录时，曾报告 arviz、torch 和 econml 中的标题违规。
    """
    out: list[Path] = []
    for root in roots:
        if root.is_file():
            out.append(root)
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part.startswith(".") for part in path.parts):
                continue
            if path.with_suffix(".ipynb").exists():
                out.append(path)
    return out


ALLOWLIST = Path(__file__).resolve().parents[2] / ".github/ci/figure-prose-recomputed.txt"


def read_allowlist(repo: Path) -> set[tuple[str, str]]:
    """A11 已知的位置，以（Notebook 源文件，表达式）表示。

    文件为空或缺失意味着每个位置都违规，这是本规则最终应达到的状态，却不是起始状态：
    修复需要在 `display()` 前绑定名称，属于代码单元格改动，因此在重新执行前 Notebook 都是过时的。
    列出当前已存在的位置，可以无须重新执行就对新增位置实施检查；
    每条记录都会在其 Notebook 下次因任何原因运行时移除。
    """
    if not ALLOWLIST.exists():
        return set()
    out: set[tuple[str, str]] = set()
    for line in ALLOWLIST.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        line = line.rstrip()
        rel, _, key = line.partition("\t")
        if key:
            out.add((rel.strip(), key))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "paths", nargs="*", type=Path, help="files or directories (default: the repo root)"
    )
    ap.add_argument(
        "--selftest", action="store_true", help="prove the rule fires and does not fire"
    )
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    repo = Path(__file__).resolve().parents[2]
    roots = args.paths or [repo]
    allowed = read_allowlist(repo)
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for path in notebook_sources(roots):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            found = check_source(path, text)
        except OSError as exc:  # 无法读取的文件不等于没有问题
            print(f"{path}: cannot read: {exc}", file=sys.stderr)
            return 2
        try:  # 仓库内路径显示为相对路径更易读；仓库外路径保持绝对形式
            rel = str(path.resolve().relative_to(repo))
        except ValueError:
            rel = str(path)
        for key, message in recomputed_sites(path, text):
            seen.add((rel, key))
            if (rel, key) not in allowed:
                found.append(message)
        problems.extend(problem.replace(str(path), rel, 1) for problem in found)

    # 清单中的位置已不存在，意味着 Notebook 已修复，对应行却未删除。
    # 报告此情况才能使清单缩减，而非腐化；否则文件会不再反映语料，却无人察觉。
    # `.github/ci/unit-test-quarantine.txt` 从另一个方向记录了同类失败。
    #
    # 只在检查整个仓库时执行。若仅指定一个文件，其他位置按构造都不在范围内，
    # 于是每个其他条目都会被报告为过时。
    if roots == [repo]:
        for rel, key in sorted(allowed - seen):
            problems.append(
                f"{ALLOWLIST.relative_to(repo)}: {rel} no longer aggregates {key!r} in "
                "generated prose - delete this line"
            )

    for problem in problems:
        print(problem)
    if problems:
        print(
            f"\n{len(problems)} figure(s) whose title, description or prose is not the figure drawn"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
