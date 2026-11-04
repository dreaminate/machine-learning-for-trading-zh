"""仅修改说明文字不应要求重新执行笔记本，也不得掩盖代码变更。

`notebook_provenance.py` 会用生成笔记本的 `.py` blob 为其加盖签名，因此任何 `.py` 修改都会被视为过时。此前仅原地改写 markdown 单元格文字可以通过检查；但改变说明的结构——删除、合并或新增单元格——则不行，而将笔记本调整为符合“三个带标签结果单元格”规则正需要这种结构改动。该门控比实际执行语义更严格：markdown 单元格在 `.py` 中是注释块，每个代码单元格都有自己的 `# %%` 标记，且 markdown 不会产生输出。

`sync-prose` 会将更新后的说明合并进已执行笔记本并重新指向签名，而无需执行任何代码。本测试固定验证其可信所需的两项性质：输出得以保留，任何代码单元格的变化都会被拒绝。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("tmp_repo")

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "notebook_provenance", REPO / ".github" / "scripts" / "notebook_provenance.py"
)
provenance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(provenance)


PY_BEFORE = """# %% [markdown]
# # A notebook
# Some prose.

# %% [markdown]
# A second paragraph, in its own cell.

# %%
total = 1 + 1
total

# %%
print(total)
"""


def _write_pair(root: Path, py_source: str) -> tuple[Path, Path]:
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
    # 模拟一次真实执行：包含真实输出和执行计数。
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            n += 1
            cell["execution_count"] = n
            cell["outputs"] = [
                {
                    "output_type": "execute_result",
                    "execution_count": n,
                    "data": {"text/plain": "2"},
                    "metadata": {},
                }
            ]
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    return py, nb_path


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """创建一次性 git 仓库，因为签名记录的是 blob，且工具会回读该对象。"""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    monkeypatch.setattr(provenance, "REPO_ROOT", tmp_path)
    return tmp_path


def _stamp(nb_path: Path, py: Path) -> None:
    # `git cat-file` 会读取对象存储；仅计算文件哈希并不会将其写入对象存储。
    # 仓库中的 .py 已提交，因此其 blob 已存在；此处需手动添加。
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["metadata"][provenance.STAMP_KEY] = {
        "source_py_blob": provenance.git_blob(py),
        "executed_at": "2026-08-01T00:00:00+00:00",
        "executor": "ml4t-gpu",
        "production": True,
        "parameters": {},
    }
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


def test_deleting_a_markdown_cell_keeps_the_outputs_and_the_stamp(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    before = json.loads(nb_path.read_text())
    n_outputs = sum(len(c.get("outputs", [])) for c in before["cells"])
    assert n_outputs == 2

    py.write_text(
        PY_BEFORE.replace("# %% [markdown]\n# A second paragraph, in its own cell.\n\n", "")
    )
    provenance.sync_prose(nb_path)

    after = json.loads(nb_path.read_text())
    assert sum(len(c.get("outputs", [])) for c in after["cells"]) == n_outputs
    stamp = after["metadata"][provenance.STAMP_KEY]
    assert stamp["source_py_blob"] == provenance.git_blob(py)
        # 当时确实由该执行器完成了执行；只有 blob 会改变。
    assert stamp["executed_at"] == "2026-08-01T00:00:00+00:00"
    assert stamp["executor"] == "ml4t-gpu"
    assert "without re-executing" in stamp["notes"]


def test_merging_two_markdown_cells_is_a_prose_edit(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(
        PY_BEFORE.replace(
            "# Some prose.\n\n# %% [markdown]\n# A second paragraph, in its own cell.\n",
            "# Some prose.\n#\n# A second paragraph, folded in.\n",
        )
    )
    provenance.sync_prose(nb_path)
    after = json.loads(nb_path.read_text())
    assert sum(len(c.get("outputs", [])) for c in after["cells"]) == 2
    assert "folded in" in "".join(
        "".join(c["source"]) for c in after["cells"] if c["cell_type"] == "markdown"
    )


def test_a_changed_constant_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(PY_BEFORE.replace("total = 1 + 1", "total = 1 + 2"))
    with pytest.raises(SystemExit, match="not a prose-only edit"):
        provenance.sync_prose(nb_path)


def test_an_added_code_cell_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(PY_BEFORE + "\n# %%\nprint('extra')\n")
    with pytest.raises(SystemExit, match="code cells in the executed source"):
        provenance.sync_prose(nb_path)


def test_retagging_a_code_cell_is_refused(repo):
    """标签存放在标记中；标签值决定某单元格是否为参数单元格。"""
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(
        PY_BEFORE.replace("# %%\ntotal = 1 + 1", '# %% tags=["parameters"]\ntotal = 1 + 1')
    )
    with pytest.raises(SystemExit, match="not a prose-only edit"):
        provenance.sync_prose(nb_path)


def test_an_unstamped_notebook_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    with pytest.raises(SystemExit, match="no provenance stamp"):
        provenance.sync_prose(nb_path)


def test_a_partial_loss_of_outputs_is_caught(repo, monkeypatch):
    """只要有一个单元格产生输出，`was_executed` 就会变为 True，因此它不是合适的门控条件。

    若更新操作保留第一个单元格的输出而删除其余输出，就会通过原门控；随后笔记本会被重新签为完整执行，但大部分内容渲染为空。现在的门控会逐个比较代码单元格的输出。
    """
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(PY_BEFORE.replace("# Some prose.", "# Some other prose."))

    real_run = subprocess.run

    def strip_second_cell(*args, **kwargs):
        result = real_run(*args, **kwargs)
        nb = json.loads(nb_path.read_text())
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        code[-1]["outputs"] = []
        nb_path.write_text(json.dumps(nb, indent=1) + "\n")
        return result

    monkeypatch.setattr(provenance.subprocess, "run", strip_second_cell)
    with pytest.raises(SystemExit, match=r"lost theirs"):
        provenance.sync_prose(nb_path)


# --- 门控对其不会放行的差异所给出的报告 -------------------------
#
# `sync-prose` 一直都存在，但 `check` 过去对所有差异都建议“在 canonical 环境中重新运行”。因此，调整标题的作者也会被要求重新执行；对 `us_equities_panel` 而言，这需要 52 小时。差异本身仍然是失败状态——已提交的 .ipynb 还带有旧说明，必须同步更新——但两种补救方式中该选择哪一种是可以判定的，因此报告应明确指出。


def test_prose_only_drift_is_classified_as_prose(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_BEFORE + "\n# %% [markdown]\n# A heading added after the run.\n", encoding="utf-8"
    )
    assert provenance.drift_is_prose_only(stamped, py) is True


def test_a_changed_constant_is_not_classified_as_prose(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(PY_BEFORE.replace("total = 1 + 1", "total = 1 + 2"), encoding="utf-8")
    assert provenance.drift_is_prose_only(stamped, py) is False


def test_added_code_cell_is_not_classified_as_prose(repo):
    """说明文字分类器必须避免的失败：新代码混在新增说明文字中一并通过。"""
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_BEFORE + "\n# %% [markdown]\n# New prose.\n\n# %%\nprint('and new code')\n",
        encoding="utf-8",
    )
    assert provenance.drift_is_prose_only(stamped, py) is False


def test_classification_agrees_with_what_sync_prose_will_accept(repo):
    """检查报告不得建议一个随后又会被拒绝的修复方式。

    `sync-prose` 使用相同的比较作为门控，因此报告判定为仅说明文字变化的差异必须确实能由该命令解决。
    """
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_BEFORE + "\n# %% [markdown]\n# A heading added after the run.\n", encoding="utf-8"
    )
    assert provenance.drift_is_prose_only(stamped, py) is True
    provenance.sync_prose(nb_path)  # 内容不一致时会抛出 SystemExit
    assert (
        provenance.git_blob(py)
        == (json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"])
    )


def test_missing_stamped_blob_is_not_called_prose(repo):
    """无法比较就不能弱化检查：缺失 blob 不得被视为仅说明文字变化。"""
    py, _ = _write_pair(repo, PY_BEFORE)
    assert provenance.drift_is_prose_only("0" * 40, py) is False


PY_WITH_ALT = """# %% [markdown]
# # A notebook with a figure

# %%
show_plotly_with_alt(fig, "The first description.")
"""


def test_changed_alt_text_is_not_classified_as_prose(repo):
    """说明清空 alt 进行比较会造成的漏洞。

    `_comparable` 会清空 alt 字面量，以便 `alt_text_only_drift` 放行已更正的描述；但该路径同时会检查笔记本的 OUTPUT 元数据是否已经包含新 alt。说明文字分类没有此项检查，而且会保留输出。因此，若它也清空 alt，仅修改源码中的 alt 就会被报告为说明文字变更，`sync-prose` 会接受该变更，笔记本虽被签为当前版本，渲染结果却仍显示旧描述。
    """
    py, nb_path = _write_pair(repo, PY_WITH_ALT)
    _stamp(nb_path, py)
    stamped = json.loads(nb_path.read_text())["metadata"][provenance.STAMP_KEY]["source_py_blob"]
    py.write_text(
        PY_WITH_ALT.replace("The first description.", "A corrected description."),
        encoding="utf-8",
    )
# alt 是第二个位置参数，只有这种形式会被 `_blank_alts` 清空。若使用关键字参数 `alt=`，两种比较都会保留它，因此测试可能未经实际检查就通过。
    before = provenance._comparable(PY_WITH_ALT)
    after = provenance._comparable(py.read_text(encoding="utf-8"))
    assert before == after, "blanked comparison must not see the change - else this is vacuous"

    assert provenance.drift_is_prose_only(stamped, py) is False
    with pytest.raises(SystemExit):
        provenance.sync_prose(nb_path)
