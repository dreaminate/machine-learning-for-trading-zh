"""门控报告必须指出能重新满足其自身判定的最省成本命令。

`source_py_blob` 会比较整个 blob，因此每次 `.py` 改动都会被视作过期。报告必须说明应如何处理；
在本次修改前，它只有两种建议：只改了 markdown 时使用 `sync-prose`，其他情况都“在 canonical 环境中重新运行”。
若只改写图形 alt 文本并将输出移入带标签的单元格——这正是遵守图形描述规则所需的操作——报告也会将其
归入第二类，要求完整执行一次。此时应使用 `sync-alt`，而 `sync-alt` 已接受这类改动；只是报告把作者
引向了别的命令。

两个分类器只有一个参数不同。`drift_is_prose_only` 比较时保留 alt 字面量，`drift_is_alt_and_prose_only`
则会将其清空；因此，第二个分类器检查的是代码单元格中是否有 alt 字面量以外的内容发生变化。两者都允许
任意 markdown 改动，因为都会丢弃纯 markdown 单元格：新增、删除、合并或重新标记这些单元格，都不会改变
代码单元格的计算结果。

下方测试的目的，是确保以下情况仍会失败：常量变化、两个代码单元格之间的 `# %%` 边界移动，以及新增语句
都属于可执行内容的漂移；清空 alt 字面量并不会改变这一点。
"""

from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

import notebook_provenance  # noqa: E402
from notebook_provenance import (  # noqa: E402
    drift_is_alt_and_prose_only,
    drift_is_prose_only,
)

EXECUTED = """# %% [markdown] tags=[]
# # A heading
#
# A paragraph of prose.

# %% tags=[]
import pandas as pd

THRESHOLD = 21

# %% [markdown] tags=[]
# Another paragraph.

# %% tags=[]
fig = make_figure(THRESHOLD)
show_plotly_with_alt(
    fig,
    "A line of the count per year. It rises steadily and then falls away sharply.",
)
"""


def _blob(text: str) -> str:
    """将 *text* 写入对象存储，并像 stamp 一样返回其哈希。"""
    out = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=REPO_ROOT,
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def stamped() -> str:
    return _blob(EXECUTED)


def _py(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "nb.py"
    path.write_text(text, encoding="utf-8")
    return path


# --- 新分类必须接受的情况 -------------------------------------------------

ALT_ONLY = EXECUTED.replace(
    '"A line of the count per year. It rises steadily and then falls away sharply.",',
    '"A line of the count of distinct symbols per year, with the year on the horizontal axis.",',
)

ALT_PLUS_MARKDOWN = ALT_ONLY.replace(
    "# %% [markdown] tags=[]\n# Another paragraph.\n",
    '# %% [markdown] tags=["results"]\n# ### Results\n#\n# The reading goes here.\n\n'
    "# %% [markdown] tags=[]\n# Another paragraph, reworded.\n",
)

RETAG_ONLY = EXECUTED.replace(
    "# %% [markdown] tags=[]\n# Another paragraph.",
    '# %% [markdown] tags=["results"]\n# Another paragraph.',
)


@pytest.mark.parametrize(
    "edited",
    [
        pytest.param(ALT_ONLY, id="alt literal alone"),
        pytest.param(ALT_PLUS_MARKDOWN, id="alt plus a new results cell and a reworded one"),
    ],
)
def test_alt_bucket_accepts(stamped: str, tmp_path: Path, edited: str) -> None:
    assert drift_is_alt_and_prose_only(stamped, _py(tmp_path, edited))


def test_markdown_alone_is_prose_not_alt(stamped: str, tmp_path: Path) -> None:
    """仅修改 markdown 时应使用成本较低的 `sync-prose`。

    两个分类器都会接受这种改动；报告先检查 `drift_is_prose_only`，因此会建议作者使用完全不改动输出元数据的命令。
    """
    py = _py(tmp_path, RETAG_ONLY)
    assert drift_is_prose_only(stamped, py)
    assert drift_is_alt_and_prose_only(stamped, py)


def test_alt_change_is_not_prose_only(stamped: str, tmp_path: Path) -> None:
    """两个分类在关键处不能重叠：`sync-prose` 必须拒绝 alt 改动。

    该命令会保留输出，因此若输出元数据没有携带 alt 改动，stamp 仍会将其视作最新，而笔记本依然显示旧文本。
    """
    assert not drift_is_prose_only(stamped, _py(tmp_path, ALT_ONLY))


# --- 仍必须重新运行的情况 ----------------------------------------------------

CONSTANT_MOVED = ALT_ONLY.replace("THRESHOLD = 21", "THRESHOLD = 42")
STATEMENT_ADDED = ALT_ONLY.replace("import pandas as pd\n", "import pandas as pd\nimport numpy\n")
BOUNDARY_MOVED = ALT_ONLY.replace(
    "import pandas as pd\n\nTHRESHOLD", "import pandas as pd\n\n# %% tags=[]\nTHRESHOLD"
)
SEMICOLON_ADDED = ALT_ONLY.replace("fig = make_figure(THRESHOLD)", "fig = make_figure(THRESHOLD);")


@pytest.mark.parametrize(
    "edited",
    [
        pytest.param(CONSTANT_MOVED, id="a constant changed"),
        pytest.param(STATEMENT_ADDED, id="a statement added"),
        pytest.param(BOUNDARY_MOVED, id="a code-cell boundary moved"),
        pytest.param(SEMICOLON_ADDED, id="display suppression changed"),
    ],
)
def test_alt_bucket_refuses_executable_drift(stamped: str, tmp_path: Path, edited: str) -> None:
    """清空 alt 字面量后，代码单元格中的其他变化仍必须被拒绝。"""
    py = _py(tmp_path, edited)
    assert not drift_is_alt_and_prose_only(stamped, py)
    assert not drift_is_prose_only(stamped, py)


def test_a_missing_stamped_blob_is_never_forgiven(tmp_path: Path) -> None:
    """没有可供比较的内容时，报告不能放宽判定：40 位十六进制值，但对象不存在。"""
    assert not drift_is_alt_and_prose_only("0" * 40, _py(tmp_path, ALT_ONLY))


# --- prose 提取流程 ------------------------------------------------------


def test_prose_prints_markdown_and_no_code(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """这些命令所服务的审阅流程：阅读文字，不改动代码。"""
    py = _py(tmp_path, EXECUTED)
    args = type("Args", (), {"notebooks": [str(py)], "all": False})()
    assert notebook_provenance._cmd_prose(args) == 0
    out = capsys.readouterr().out
    assert "A paragraph of prose." in out
    assert "Another paragraph." in out
    assert "markdown cell 1" in out and "markdown cell 2" in out
    assert "THRESHOLD" not in out
    assert "show_plotly_with_alt" not in out


def test_prose_reports_a_cells_tags(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """编辑者将结果移入带标签的单元格时，必须能看到哪些单元格已经带有标签。"""
    py = _py(tmp_path, RETAG_ONLY)
    args = type("Args", (), {"notebooks": [str(py)], "all": False})()
    notebook_provenance._cmd_prose(args)
    assert 'tags=["results"]' in capsys.readouterr().out


# --- stamp 对应的 blob 必须存在，上述流程才可执行 ---------------


def _in_object_store(sha: str) -> bool:
    return (
        subprocess.run(
            ["git", "cat-file", "-e", sha], cwd=REPO_ROOT, capture_output=True
        ).returncode
        == 0
    )


def test_a_recorded_blob_is_in_the_object_store(tmp_path: Path) -> None:
    """上面的每个分类器都会读取 stamp 对应的 blob，因此记录了一个不存在于存储中的 blob，
    会使所有低成本处理路径都无法执行；失败消息会提示 "Re-run it"。

    ``nb-run`` 执行的是工作树中的内容，因此 ``.py`` 已经执行、但当时的版本尚未提交，是常见的任务中间状态。
    第二种情况会带来双重影响：成功同步后 stamp 会更新为新 blob，因此同一会话中的下一次同步会因前一次刚写入
    的 sha 而拒绝。2026-09-11，两个团队分别遇到了这个问题。
    """
    # 每次运行都使用唯一内容。`git hash-object` 对内容而非路径计算哈希；如果正文固定，第一次运行就会将对象
    # 留在存储中，此后“未存储”这一分支都会空洞地通过，测试第二次运行时也无法失败。
    py = _py(tmp_path, f"{EXECUTED}\n# never committed: {uuid.uuid4()}\n")
    assert not _in_object_store(notebook_provenance.git_blob(py))
    assert _in_object_store(notebook_provenance.git_blob(py, write=True))


def test_a_stored_blob_resolves_for_the_classifiers(tmp_path: Path) -> None:
    """验证存储的用途：先为一个版本计算哈希，再编辑，并据此进行分类。"""
    py = _py(tmp_path, EXECUTED)
    stamped = notebook_provenance.git_blob(py, write=True)
    py.write_text(ALT_PLUS_MARKDOWN, encoding="utf-8")
    assert drift_is_alt_and_prose_only(stamped, py)


# --- prose 必须按原有格式呈现，不能压平层次 --------------------

INDENTED = """# ---
# jupyter:
#   jupytext:
#     text_representation:
#       format_name: percent
# ---

# %% [markdown]
# # A heading
#
# ```yaml
# features:
#   - name: rsi
#     params:
#       period: 14
# ```
#
# - a list item
#   - nested under it

# %%
x = 1
"""


def test_prose_keeps_markdown_indentation(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """markdown 中的行首空白具有意义，因此只能移除前缀。

    在 `#` 之后调用 `lstrip()` 会压平 fenced YAML 代码块和每一层嵌套列表；审阅中发现的情况确实存在：
    `10_ml4t_library_ecosystem` 有一个嵌套四层的 `features:` 块，被压平成单层显示，因此 `prose` 展示了
    笔记本中并不存在的文字。
    """
    args = type("Args", (), {"notebooks": [str(_py(tmp_path, INDENTED))], "all": False})()
    notebook_provenance._cmd_prose(args)
    out = capsys.readouterr().out
    assert "  - name: rsi" in out
    assert "      period: 14" in out
    assert "  - nested under it" in out
    assert "- name: rsi" in out and "\n- name: rsi" not in out


def test_prose_does_not_count_the_jupytext_header(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """`_percent_cells` 会为 header 创建一个没有标记的首项，但它不是单元格。

    将其计入会使每个 `--all` 位置和总数都多 1。INDENTED 在 header 后恰好有两个单元格，
    第一个是 markdown 单元格。
    """
    args = type("Args", (), {"notebooks": [str(_py(tmp_path, INDENTED))], "all": True})()
    notebook_provenance._cmd_prose(args)
    assert "(cell 1 of 2)" in capsys.readouterr().out
