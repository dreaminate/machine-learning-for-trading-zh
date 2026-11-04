"""第四级同步流程：移除未被引用的导入不需要重新执行笔记本。

`source_py_blob` 会比较整个文件，因此删除 `import numpy` 也会被判为过时，报告要求重新执行。AGENTS.md 第 6 条已说明无需重新执行——不会改变任何计算值的修复本就不需要重新执行——但规定与门控是两回事。门控会拒绝提交，而第 5 条又规定不得绕过钩子；若没有此同步级别，含 734 条输出的笔记本中的无用导入就完全无法移除。对 etfs/13_model_analysis 的实测显示：修改 .py 后，对配对文件运行 `jupytext --update`，输出不变，但 `check` 仍会以 STALE 退出码 1 结束。

与前三个同步级别不同，这一等级无法通过构造保证安全。markdown 单元格在 .py 中是注释块；alt 字面量会作为元数据进入输出，而图像字节看不到这段元数据；经过清理的路径则会与清理器自身的输出比较。一个未被引用的导入可能通过副作用改变代码单元格的计算结果；仅阅读源码无法区分这种情况与真正无用的导入——例如为了 cudart 符号顺序而导入的 `import torch`，本来就没有代码引用。下方列出了限制范围：带有 `# noqa: F401` 的导入、带有其他任何注释的导入、新增而非删除的导入、删除后会使末尾表达式显示在 Jupyter 输出中的导入，以及代码单元格中的其他任何修改，都会被拒绝。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

import notebook_provenance  # noqa: E402
from notebook_provenance import (  # noqa: E402
    _comparable,
    _ends_in_an_expression,
    _unused_imports_removed,
    code_cells_only,
    drift_is_prose_only,
    drift_is_unused_import_only,
)

EXECUTED = """# %% [markdown] tags=[]
# # A heading
#
# A paragraph of prose.

# %% tags=[]
import json
from pathlib import Path

import pandas as pd

THRESHOLD = 21

# %% [markdown] tags=[]
# Another paragraph.

# %% tags=[]
frame = pd.DataFrame({"n": [THRESHOLD]})
show_with_alt(frame, "A one-row table of the threshold.")
"""

CLEANED = EXECUTED.replace("import json\nfrom pathlib import Path\n\n", "")


def _blob(text: str) -> str:
    """像签名工具一样，将*文本*写入对象存储并返回其哈希。"""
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


# --- 标准化器 ------------------------------------------------------------------


def test_normalizer_ignores_the_repository_config() -> None:
    """`--isolated` 至关重要：pyproject.toml 在整个仓库范围内关闭了 F401。

    若读取该配置，输入会原样返回，所有比较都会轻易通过，分类器就会将真实可执行代码变更误判为移除导入。
    """
    assert "F401" in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    normalized = _unused_imports_removed(EXECUTED)
    assert "import json" not in normalized
    assert "from pathlib import Path" not in normalized
    # 两个单元格之后会引用 pandas，因此它不是无用导入，必须保留。
    assert "import pandas as pd" in normalized


def test_normalizer_keeps_a_suppressed_import() -> None:
    """标准化后仍会保留带 `# noqa: F401` 的导入，因此可以检测到该导入被移除。"""
    source = EXECUTED.replace("import json\n", "import torch  # noqa: F401\n")
    assert "import torch  # noqa: F401" in _unused_imports_removed(source)


# --- 此同步级别必须接受的情况 -------------------------------------------------------

CLEANED_PLUS_MARKDOWN = CLEANED.replace(
    "# %% [markdown] tags=[]\n# Another paragraph.",
    '# %% [markdown] tags=["results"]\n# ### Results\n#\n# The reading goes here.',
)


@pytest.mark.parametrize(
    "edited,expected",
    [
        pytest.param(CLEANED, ["Path", "json"], id="two unreferenced imports removed"),
        pytest.param(
            CLEANED_PLUS_MARKDOWN, ["Path", "json"], id="removal plus a retagged markdown cell"
        ),
    ],
)
def test_tier_accepts(stamped: str, tmp_path: Path, edited: str, expected: list[str]) -> None:
    ok, removed = drift_is_unused_import_only(stamped, _py(tmp_path, edited))
    assert ok
    assert sorted(removed) == expected


def test_prose_tier_refuses_an_import_removal(stamped: str, tmp_path: Path) -> None:
    """各个同步级别的职责互不重叠。删除导入会改变 AST，因此 sync-prose 必须拒绝处理。"""
    assert not drift_is_prose_only(stamped, _py(tmp_path, CLEANED))


def test_tier_refuses_a_markdown_only_edit(stamped: str, tmp_path: Path) -> None:
    """没有移除任何内容，因此应由 sync-prose 处理，检查报告也必须指向该级别。"""
    edited = EXECUTED.replace("# Another paragraph.", "# Another paragraph, reworded.")
    ok, removed = drift_is_unused_import_only(stamped, _py(tmp_path, edited))
    assert not ok
    assert removed == []


# --- 仍须重新执行笔记本的情况 ------------------------------------------------------
#
# 每个案例都同时指定实际执行的源码与修改内容，因为其中两项拒绝条件取决于已签名源码原本包含什么。若所有案例共用同一份已签名夹具，两项标注检查都会退化为部分清理案例，而注释拒绝测试虽然通过，却没有提供任何覆盖——删除该注释不会改变结果。

ONE_DEAD = EXECUTED.replace("from pathlib import Path\n", "")
ANNOTATED_NOQA = ONE_DEAD.replace("import json\n", "import torch  # noqa: F401\n")
ANNOTATED_PROSE = ONE_DEAD.replace("import json\n", "import json  # kept for the next stage\n")

CASES = [
    pytest.param(
        EXECUTED,
        EXECUTED.replace("import json\n", ""),
        id="one dead import removed and another left behind",
    ),
    pytest.param(
        ANNOTATED_NOQA,
        ANNOTATED_NOQA.replace("import torch  # noqa: F401\n", ""),
        id="a noqa-suppressed import removed",
    ),
    pytest.param(
        ANNOTATED_PROSE,
        ANNOTATED_PROSE.replace("import json  # kept for the next stage\n", ""),
        id="an import carrying any other comment removed",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace("import pandas as pd\n", "import pandas as pd\nimport numpy\n"),
        id="an unreferenced import added",
    ),
    pytest.param(
        EXECUTED, CLEANED.replace("import pandas as pd\n\n", ""), id="a referenced import removed"
    ),
    pytest.param(
        EXECUTED, CLEANED.replace("THRESHOLD = 21", "THRESHOLD = 42"), id="a constant changed"
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace("THRESHOLD = 21", "THRESHOLD = 21\nOFFSET = 3\nprint(OFFSET)"),
        id="a statement added",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace(
            "import pandas as pd\n\nTHRESHOLD", "import pandas as pd\n\n# %% tags=[]\nTHRESHOLD"
        ),
        id="a code-cell boundary moved",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace(
            'show_with_alt(frame, "A one-row table of the threshold.")',
            'show_with_alt(frame, "A one-row table of the threshold.");',
        ),
        id="display suppression changed",
    ),
    pytest.param(
        EXECUTED,
        CLEANED.replace(
            "# %% tags=[]\nframe = pd.DataFrame", '# %% tags=["results"]\nframe = pd.DataFrame'
        ),
        id="a code cell retagged",
    ),
]


@pytest.mark.parametrize("executed,edited", CASES)
def test_tier_refuses(tmp_path: Path, executed: str, edited: str) -> None:
    ok, _removed = drift_is_unused_import_only(_blob(executed), _py(tmp_path, edited))
    assert not ok


def test_a_ruff_that_cannot_be_imported_is_a_refusal_not_a_no_op(
    monkeypatch, tmp_path: Path
) -> None:
    """缺少 ruff 时会以退出码 1 结束，与发现 lint 问题时一致；不能将其解释为“无需修复”。

    `test-unit` 未安装 ruff。在该环境中运行 `python -m ruff` 会以退出码 1 结束并报告 "No module named ruff"；首版标准化器却将其视为运行完成，读回未经修改的文件，并将所有差异都报告为可执行代码变化。该同步级别实际上没有生效，却无人发现——唯一症状是本文件中三个断言失败；未运行这些断言的作业不会发现任何问题。`sync-imports` 会拒绝所有笔记本，并报告代码单元格发生了移动，这看起来与合理拒绝完全相同。
    """
    real = importlib.util.find_spec

    monkeypatch.setattr(
        notebook_provenance.importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name == "ruff" else real(name, *a, **k),
    )
    assert _unused_imports_removed(EXECUTED) is None
    ok, removed = drift_is_unused_import_only(_blob(EXECUTED), _py(tmp_path, CLEANED))
    assert not ok
    assert removed == []


def test_a_warning_on_stderr_does_not_disarm_the_normalizer(monkeypatch) -> None:
    """Ruff 成功运行后也会向 stderr 输出警告，因此不能以 stderr 是否为空作为判断标准。

    ruff 0.15.14 的实测结果：`check --no-cache <empty dir>` 会以退出码 0 结束，并在 stderr 中输出 "No Python files found under the given path(s)"；`check --isolated --select D203,D211,F401` 会以退出码 1 结束，在 stdout 中输出 12 行真实诊断，同时在 stderr 中警告规则不兼容。当前函数使用的 argv 不会触发这两种情况——单个 `--select` 不会产生冲突，且传入路径是明确存在的文件——但仅需更改一个标记或升级一个 ruff 版本就可能触发。若标准化器因任意 stderr 输出而拒绝，就会再次悄然失效。
    """
    real_run = notebook_provenance.subprocess.run

    def warn_but_work(cmd, *args, **kwargs):
        result = real_run(cmd, *args, **kwargs)
        if len(cmd) > 2 and cmd[1:3] == ["-m", "ruff"]:
            return subprocess.CompletedProcess(
                cmd, result.returncode, result.stdout, "warning: something ruff felt like saying\n"
            )
        return result

    monkeypatch.setattr(notebook_provenance.subprocess, "run", warn_but_work)
    normalized = _unused_imports_removed(EXECUTED)
    assert normalized is not None
    assert "import json" not in normalized
    assert "import pandas as pd" in normalized


def test_tier_refuses_a_stamped_blob_that_is_gone(tmp_path: Path) -> None:
    """没有存档源码就无法比较；比较过程无法读取时，不能因此弱化检查报告。"""
    ok, removed = drift_is_unused_import_only("0" * 40, _py(tmp_path, CLEANED))
    assert not ok
    assert removed == []


# --- 对显示行为变化的拒绝 --------------------------------------------------------------
#
# 删除导入后会改变笔记本输出，但不会改变其计算内容；其他比较都无法发现这一点：两边标准化后源码相同、代码单元格 AST 一致，且保留的输出数量相同，无论笔记本是否重新执行都会如此。

TRAILING_IMPORT = """# %% [markdown] tags=[]
# # A heading

# %% tags=[]
import pandas as pd

frame = pd.DataFrame({"n": [21]})
frame
import json
"""

LEADING_IMPORT = """# %% [markdown] tags=[]
# # A heading

# %% tags=[]
import json

import pandas as pd

frame = pd.DataFrame({"n": [21]})
frame
"""

NO_IMPORT = """# %% [markdown] tags=[]
# # A heading

# %% tags=[]
import pandas as pd

frame = pd.DataFrame({"n": [21]})
frame
"""


def test_tier_refuses_a_removal_that_exposes_a_trailing_expression(tmp_path: Path) -> None:
    """若 `frame` 后接 `import json`，单元格不会显示结果；删除该导入后则会渲染一张表格。

    已提交的笔记本保留的是导入语句位于单元格末尾时的输出；若放行此修改，就会为一份源码重新签名，而下次执行会产生当前 .ipynb 中不存在的输出。此配对在该同步级别的其他比较中都会通过，因此必须专门设置此项拒绝检查，而不能依赖其他检查结果。
    """
    ok, removed = drift_is_unused_import_only(_blob(TRAILING_IMPORT), _py(tmp_path, NO_IMPORT))
    assert not ok
    assert removed == []


def test_tier_accepts_a_removal_in_front_of_a_trailing_expression(tmp_path: Path) -> None:
    """修改前后最后一条语句都是 `frame`，因此显示结果不变。

    这是规则的反向检查。若没有该检查，门控即使拒绝所有以表达式结尾的单元格，也仍会通过正向测试；这只是保守处理，而非可判定的规则。
    """
    ok, removed = drift_is_unused_import_only(_blob(LEADING_IMPORT), _py(tmp_path, NO_IMPORT))
    assert ok
    assert removed == ["json"]


def test_nothing_the_tier_compares_separates_the_two_display_cases() -> None:
    """分类器使用的比较方式无法区分应拒绝与应接受的配对。

    本测试固定了拒绝规则的作用。两个已签名源码标准化后得到相同的代码单元格 AST——末尾导入和开头导入只是语句顺序不同，修复后两者都被删除——因此拒绝一种而接受另一种的检查必须独立存在，不能依赖 AST 比较。若后续修改使该比较能够区分两者，本测试就会失败；届时可以重新审查显示检查，而非保留一个已由其他检查覆盖的判断。
    """
    trailing = code_cells_only(_comparable(_unused_imports_removed(TRAILING_IMPORT)))
    leading = code_cells_only(_comparable(_unused_imports_removed(LEADING_IMPORT)))
    assert trailing is not None
    assert trailing == leading


@pytest.mark.parametrize(
    "body,expected",
    [
        pytest.param("frame = 1\nframe", True, id="a trailing expression"),
        pytest.param("frame = 1\nframe\nimport json", False, id="a trailing import"),
        pytest.param("frame = 1", False, id="a trailing assignment"),
        pytest.param("frame = 1\nframe;", True, id="a semicolon does not change the statement"),
        pytest.param("", False, id="an empty cell"),
        pytest.param("frame =", None, id="a body that does not parse"),
    ],
)
def test_the_display_predicate(body: str, expected: bool | None) -> None:
    """Jupyter 是否渲染输出只取决于最后一条语句的类型，与单元格其他内容无关。

    分号会在运行时抑制显示，但不会改变语句本身，因此此处为 True；`_comparable` 会单独保留分号标记，而说明文字同步级别已会拒绝对此标记的修改。
    """
    assert _ends_in_an_expression(body) is expected
