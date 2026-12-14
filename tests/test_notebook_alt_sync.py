"""更正图表说明不应要求重新执行笔记本，也必须经过验证。

该机制包含两部分，而在 2026-09-08 之前只实现了其中一部分。

`alt_text_only_drift` 会判断 `.py` 文件相对其签名的变化是否仅涉及 alt 文本。它的第二部分应要求磁盘上的输出已经包含更正后的字符串，这样“修改了 .py，但执行输出中的 alt 仍是旧内容”就会继续被判为过时。此前它从笔记本自身的单元格源码中读取 alt，而这恰是生成那些输出的源码；因此相当于拿执行结果与其自身比较，所有已执行笔记本都会通过，却无法评判当前编辑。实测发现：在 `cme_futures/03_financial_features.py` 的纯文本 alt 后追加一句话后，检查报告为 ALT-TEXT ONLY 并允许提交，但渲染出的 alt 仍是旧内容。

让该检查真正生效后，更正过的 alt 会被准确识别为过时；但若没有另一部分，这样仍毫无用处，因为没有机制能将新字符串写入输出元数据，文档所述的低成本路径也就永远无法使用。`sync-alt` 补上了这一部分。它是可靠的，因为 `show_plotly_with_alt` 从 `fig._repr_mimebundle_()` 获取图像，该接口不会读取 alt 字符串；因此它生成的文件与重新执行笔记本产生的文件逐字节相同。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("tmp_repo")

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "notebook_provenance", REPO / ".github" / "scripts" / "notebook_provenance.py"
)
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)

PLAIN = """# %% [markdown]
# # A notebook

# %%
from utils.style import show_plotly_with_alt

show_plotly_with_alt(fig, "Bars sorted from tallest at the left to shortest at the right.")
"""

KEYWORD = """# %% [markdown]
# # A notebook

# %%
from utils.style import show_plotly_with_alt

show_plotly_with_alt(fig, alt="Bars sorted from tallest at the left to shortest at the right.")
"""


COMPUTED = """# %% [markdown]
# # A notebook

# %%
from utils.style import show_plotly_with_alt

show_plotly_with_alt(fig, f"IC of {ic:.3f} over {n} folds.")
"""


def _write_pair(root: Path, py_source: str, alt: str) -> tuple[Path, Path]:
    py = root / "demo.py"
    py.write_text(py_source, encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupytext",
            "--to",
            "ipynb",
            "--output",
            str(root / "demo.ipynb"),
            str(py),
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
    )
    nb_path = root / "demo.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        n += 1
        cell["execution_count"] = n
        cell["outputs"] = [
            {
                "output_type": "display_data",
                "data": {"image/png": "iVBOR"},
                "metadata": {"image/png": {"alt": alt}},
            }
        ]
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return py, nb_path


@pytest.fixture
def repo(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    monkeypatch.setattr(provenance, "REPO_ROOT", tmp_path)
    return tmp_path


def _stamp(nb_path: Path, py: Path) -> str:
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    blob = provenance.git_blob(py)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["metadata"][provenance.STAMP_KEY] = {
        "source_py_blob": blob,
        "executed_at": "2026-08-01T00:00:00+00:00",
        "executor": "ml4t-gpu",
        "production": True,
        "parameters": {},
    }
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return blob


def _drift(nb_path: Path, py: Path, blob: str) -> bool:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return provenance.alt_text_only_drift(blob, py, nb)


def test_an_alt_the_outputs_do_not_carry_is_not_alt_text_only_drift(repo):
    """复现本文件要防止的缺陷：此前门控会放行这种情况。"""
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right."
    )
    blob = _stamp(nb_path, py)
    py.write_text(PLAIN.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    assert _drift(nb_path, py, blob) is False


def test_an_alt_the_outputs_do_carry_is_alt_text_only_drift(repo):
    """验证未命中情形。若没有此测试，上方测试面对一个始终返回 no 的门控也会通过。"""
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right edge."
    )
    blob = _stamp(nb_path, py)
    py.write_text(PLAIN.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    assert _drift(nb_path, py, blob) is True


def test_sync_alt_writes_the_correction_into_the_outputs(repo):
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right."
    )
    blob = _stamp(nb_path, py)
    py.write_text(PLAIN.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    provenance.sync_alt(nb_path)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    alts = [
        (o["metadata"]["image/png"]["alt"])
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if "image/png" in (o.get("data") or {})
    ]
    assert alts == ["Bars sorted from tallest at the left to shortest at the right edge."]
    assert nb["metadata"][provenance.STAMP_KEY]["executed_at"] == "2026-08-01T00:00:00+00:00"
    assert nb["metadata"][provenance.STAMP_KEY]["source_py_blob"] != blob
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    assert _drift(nb_path, py, nb["metadata"][provenance.STAMP_KEY]["source_py_blob"]) is True


def test_sync_alt_keeps_the_interpolated_values_of_a_computed_alt(repo):
    """数据值需要内核，而其周围的说明文字不需要。"""
    py, nb_path = _write_pair(repo, COMPUTED, "IC of 0.031 over 5 folds.")
    _stamp(nb_path, py)
    py.write_text(
        COMPUTED.replace(
            'f"IC of {ic:.3f} over {n} folds."', 'f"Rank IC of {ic:.3f} across {n} folds."'
        ),
        "utf-8",
    )
    provenance.sync_alt(nb_path)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    alt = next(
        o["metadata"]["image/png"]["alt"]
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if "image/png" in (o.get("data") or {})
    )
    assert alt == "Rank IC of 0.031 across 5 folds."


def test_sync_alt_refuses_a_changed_constant(repo):
    """这是针对 alt 的例外，不是绕过门控的途径。"""
    py, nb_path = _write_pair(
        repo, PLAIN, "Bars sorted from tallest at the left to shortest at the right."
    )
    _stamp(nb_path, py)
    py.write_text(
        PLAIN.replace("show_plotly_with_alt(fig,", "show_plotly_with_alt(other_fig,"), "utf-8"
    )
    with pytest.raises(SystemExit, match="Re-run the notebook"):
        provenance.sync_alt(nb_path)


def test_sync_alt_refuses_a_computed_alt_that_interpolates_differently(repo):
    """数值数量变化会改变 alt 所表达的内容，而非仅改变措辞。

    在进入拼接步骤之前即拒绝：新增的 ``FormattedValue`` 是 AST 节点，因此对清除文本后的 AST 进行比较时会发现该节点，并报告代码单元格发生变化。错误消息指出单元格而非字符串插值，这样描述是准确的——实际发生变化的是调用。
    """
    py, nb_path = _write_pair(repo, COMPUTED, "IC of 0.031 over 5 folds.")
    _stamp(nb_path, py)
    py.write_text(
        COMPUTED.replace(
            'f"IC of {ic:.3f} over {n} folds."', 'f"IC of {ic:.3f} over {n} folds, worst {lo:.3f}."'
        ),
        "utf-8",
    )
    with pytest.raises(SystemExit, match="Re-run the notebook"):
        provenance.sync_alt(nb_path)


@pytest.mark.parametrize(
    ("old_segments", "new_segments", "carried", "expected"),
    [
        (
            ("IC of ", " over ", " folds."),
            ("Rank IC of ", " across ", " folds."),
            "IC of 0.031 over 5 folds.",
            "Rank IC of 0.031 across 5 folds.",
        ),
        # 单个片段不执行插值，因此整个 alt 都是说明文字，内容必须相同。
        (("Sharpe 1.24",), ("Annualised Sharpe 1.24",), "Sharpe 1.24", "Annualised Sharpe 1.24"),
        (("Sharpe ",), ("Annualised Sharpe ",), "Sharpe 1.24", None),
        # 从左向右扫描会取分隔符的第一次出现；此处它是数值中的小数点：数值会被读为 "0"，"031." 则会接在新说明之后，生成 "IC 0 overall.031." 并被签为当前版本。
        # 要排除此类解析，必须将最后一个片段锚定在字符串末尾。
        (("IC ", "."), ("IC ", " overall."), "IC 0.031.", "IC 0.031 overall."),
        # 多个拆分方式都与源码一致，因此无法判断笔记本原本想表达哪一种。应拒绝处理，而非猜测。
        ((" ", " ", " "), ("x ", " y ", " z"), "a b c d", None),
        # 待填补的间隔数比可用值的数量多一个。
        (("A ", " chart."), ("A ", " plot.", " Extra."), "A bar chart.", None),
        # 原有 alt 根本不是由这些片段生成的。
        (
            ("IC of ", " over ", " folds."),
            ("Rank IC of ", " across ", " folds."),
            "something else entirely",
            None,
        ),
    ],
)
def test_splice_keeps_the_values_and_refuses_what_it_cannot_place(
    old_segments, new_segments, carried, expected
):
    """拼接操作使计算生成的 alt 可以在无内核的情况下更正，因此要直接固定检查这一点；`sync_alt` 会在更早阶段拒绝这些结构，无法进入此处。"""
    assert provenance._splice_alt(old_segments, new_segments, carried) == expected


def test_code_bodies_drops_the_preamble_so_cells_line_up(repo):
    """`_percent_cells` 会将标记前的文件头标为 `code`，但笔记本中并不存在与之对应的单元格。

    此处若差一，并非单纯错位，而是会拒绝所有笔记本；alt 例外便会悄然失效，所有更正 alt 又都要重新执行笔记本。
    """
    src = "# ---\n# jupyter: meta\n# ---\n\n# %% [markdown]\n# Prose.\n\n# %%\nx = 1\n"
    assert len(provenance._code_bodies(src)) == 1
    assert provenance._code_bodies(src)[0].strip() == "x = 1"


def test_blank_alts_sees_an_alt_passed_by_keyword(repo):
    """复现缺陷：alt 是一个位置参数，因此该调用被跳过，从未清空相应字段。

    修复时对主分支进行统计发现：8 个文件中有 38 次调用通过关键字传递 alt，另有 1,033 次通过位置参数传递。38 个关键字调用均位于第 7 章，该章已合并，因此任何措辞修正都需要重新执行笔记本。
    """
    positional = provenance._blank_alts('show_plotly_with_alt(fig, "A bar chart.")')
    keyword = provenance._blank_alts('show_plotly_with_alt(fig, alt="A bar chart.")')
    assert positional is not None and keyword is not None
    assert positional[1] == ["A bar chart."]
    assert keyword[1] == ["A bar chart."], "an alt= call reports no alt at all"


def test_blank_alts_reports_a_call_that_names_no_alt_as_unknowable(repo):
    """验证未命中情形：读取关键字时不得为原本没有 alt 的调用凭空添加 alt。

    即使此测试在关键字修复前后都会通过，也应保留。若检查器为每个调用都报告 alt，其他三个测试仍会全部通过；该测试确保它们验证的是关键字处理，而非增加报告数量。若一条规则无法编写一个必须失败的反例，它就不算真正的规则。
    """
    tree_and_alts = provenance._blank_alts("show_plotly_with_alt(fig)")
    assert tree_and_alts is not None
    assert tree_and_alts[1] == []


def test_a_corrected_keyword_alt_is_alt_text_only_drift(repo):
    """与位置参数情形采用相同约定，这正是本次修复的目标。"""
    py, nb_path = _write_pair(
        repo, KEYWORD, "Bars sorted from tallest at the left to shortest at the right edge."
    )
    blob = _stamp(nb_path, py)
    py.write_text(KEYWORD.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    assert _drift(nb_path, py, blob) is True


def test_sync_alt_writes_a_keyword_correction_into_the_outputs(repo):
    """端到端验证低成本路径：修复前，此路径会让输出仍保留旧内容。"""
    py, nb_path = _write_pair(
        repo, KEYWORD, "Bars sorted from tallest at the left to shortest at the right."
    )
    _stamp(nb_path, py)
    py.write_text(KEYWORD.replace("shortest at the right.", "shortest at the right edge."), "utf-8")
    provenance.sync_alt(nb_path)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    alts = [
        o["metadata"]["image/png"]["alt"]
        for c in nb["cells"]
        for o in c.get("outputs", [])
        if "image/png" in (o.get("data") or {})
    ]
    assert alts == ["Bars sorted from tallest at the left to shortest at the right edge."]
