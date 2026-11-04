"""stamp 会记录运行产物及生成这些产物的代码。

`source_py_blob` 回答一个问题：自从有人为此笔记本写入 stamp 后，与之配对的 `.py` 是否发生过变化。
读者能看到的另两类内容不在它的覆盖范围内。

**运行输出。** 即使 `.py` 未改动，笔记本也可能带着更早某次运行的输出通过过期检查。曾有一项已被替代的结果
确实通过了这条路径：在 `nohup ... &` 下执行 `nbconvert --execute --inplace` 会以 0 退出，却不重写笔记本；
于是 stamp 被写入仍保留上一次运行图形的文件，而仓库中的所有检查都会放行。

**代码库。** 案例研究中的数值由 `case_studies/utils/*.py` 计算，但 stamp 从未覆盖这些文件。#606 一次性修改了
九个案例研究中的 `causal.py`；`cme_futures` 人工发现，已提交的输出描述的是代码树中已不存在的代码：
`fwd_ret_5d` 的 `analysis_rows` 从 88695 变为 88633，相关的每个 `request_hash` 也都发生变化。仓库中没有任何
检查能回答“本次运行使用的是不是当前代码”。

两者都会在写入 stamp 时记录，并由 `check` 重新计算。运行输出摘要会使门控失败，因为摘要不匹配意味着笔记本
并非其声称的那次运行。代码库摘要只报告而不判失败：根据 #917 的测量结果，若当时让它判失败，至少会阻止三个
案例研究中的五本笔记本；是否将其升级为失败条件，应与能否查看该结果分开决定。

在这两个字段出现前写入的 stamp 都没有它们，因此只计数而不判失败；本次修改落地时共有 423 个。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

pytestmark = pytest.mark.usefixtures("tmp_repo")

import notebook_provenance  # noqa: E402
from notebook_provenance import (  # noqa: E402
    check_all,
    library_digest,
    outputs_digest,
    repo_local_sources,
    stamp_notebook,
)


def _code_cell(source: str, outputs: list[dict], execution_count: int | None = 1) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source,
        "outputs": outputs,
        "execution_count": execution_count,
    }


def _stream(text: str) -> dict:
    return {"output_type": "stream", "name": "stdout", "text": [text]}


def _notebook(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


# -----------------------------------------------------------------------------
# outputs_digest
# -----------------------------------------------------------------------------


def test_a_changed_output_changes_the_digest():
    """核心约定：存储的结果属于 stamp 的覆盖范围。"""
    before = _notebook([_code_cell("print(sharpe)", [_stream("0.81\n")])])
    after = _notebook([_code_cell("print(sharpe)", [_stream("0.42\n")])])

    assert outputs_digest(before) != outputs_digest(after)


def test_re_running_the_same_cells_renumbers_without_moving_the_digest():
    """`execution_count` 是 kernel 的计数器，不是运行结果。

    笔记本重新执行并得到相同值时，摘要必须保持不变；否则每次重跑都会被视作结果变化，
    这项检查也就只会制造噪声。
    """
    outputs = [_stream("0.81\n")]
    first = _notebook([_code_cell("print(sharpe)", outputs, execution_count=1)])
    second = _notebook([_code_cell("print(sharpe)", outputs, execution_count=7)])

    assert outputs_digest(first) == outputs_digest(second)


def test_an_execution_count_inside_an_output_is_ignored_too():
    """`execute_result` 中也带有自己的计数器，嵌套在下一层。"""
    result = {"output_type": "execute_result", "data": {"text/plain": ["3"]}}
    first = _notebook([_code_cell("1 + 2", [{**result, "execution_count": 1}])])
    second = _notebook([_code_cell("1 + 2", [{**result, "execution_count": 9}])])

    assert outputs_digest(first) == outputs_digest(second)


def test_papermills_injected_cell_does_not_move_the_digest():
    """`nb-run.sh` 会先写入 stamp 再删除注入单元格，因此摘要不能包含该单元格。

    两端的顺序都有明确要求：stamper 会将参数声明与注入单元格交叉核对，因此必须先运行；而必须在
    `jupytext --sync` 将参数值写入配对的 `.py` 之前删除该单元格。若摘要包含该单元格，描述的就是一个从未
    提交过的笔记本；于是每次带参数的生产运行都会在无人修改过的文件上报告 OUTPUTS CHANGED。
    """
    committed = _notebook([_code_cell("print(sharpe)", [_stream("0.81\n")])])
    executed = _notebook(
        [
            {
                "cell_type": "code",
                "metadata": {"tags": ["injected-parameters"]},
                "source": "REPLACE_HOLDOUT = True\n",
                "outputs": [],
                "execution_count": None,
            },
            _code_cell("print(sharpe)", [_stream("0.81\n")]),
        ]
    )

    assert outputs_digest(executed) == outputs_digest(committed)


def test_the_parameters_cell_itself_is_still_covered():
    """只排除 papermill 注入的残留单元格，不排除笔记本自己的 parameters 单元格。

    读者会编辑该单元格的源码，它也可能包含输出；若将其从摘要中排除，带有 stamp 的笔记本就可以修改自身声明，
    而门控无法发现。
    """
    before = _notebook(
        [
            {
                "cell_type": "code",
                "metadata": {"tags": ["parameters"]},
                "source": "LABEL = 'fwd_ret_5d'\n",
                "outputs": [_stream("fwd_ret_5d\n")],
                "execution_count": 1,
            }
        ]
    )
    after = _notebook(
        [
            {
                "cell_type": "code",
                "metadata": {"tags": ["parameters"]},
                "source": "LABEL = 'fwd_ret_5d'\n",
                "outputs": [_stream("fwd_ret_21d\n")],
                "execution_count": 1,
            }
        ]
    )

    assert outputs_digest(before) != outputs_digest(after)


def test_editing_prose_does_not_change_the_digest():
    """`sync-prose` 的目的就是让 markdown 改动无需重跑；此处确保这一点。"""
    code = _code_cell("print(sharpe)", [_stream("0.81\n")])
    before = _notebook([{"cell_type": "markdown", "metadata": {}, "source": "## A"}, code])
    after = _notebook([{"cell_type": "markdown", "metadata": {}, "source": "## B"}, code])

    assert outputs_digest(before) == outputs_digest(after)


def test_the_digest_is_over_the_parsed_notebook_not_its_bytes(tmp_path: Path):
    """JSON 重新排版不能被视作结果发生变化。"""
    nb = _notebook([_code_cell("print(sharpe)", [_stream("0.81\n")])])
    compact = json.loads(json.dumps(nb, separators=(",", ":")))
    spaced = json.loads(json.dumps(nb, indent=4))

    assert outputs_digest(compact) == outputs_digest(spaced)


# -----------------------------------------------------------------------------
# library_digest
# -----------------------------------------------------------------------------


def test_a_case_study_notebook_reaches_the_helpers_that_compute_its_numbers():
    """#917 提交时所依据的具体案例。

    因果笔记本的数值由 `case_studies/utils/causal.py` 计算，而这正是 `source_py_blob` 未覆盖的文件。
    """
    py = REPO_ROOT / "case_studies/etfs/12_causal_dml.py"
    if not py.exists():
        pytest.skip("the etfs causal notebook is not in this tree")

    reached = {p.relative_to(REPO_ROOT).as_posix() for p in repo_local_sources(py)}

    assert "case_studies/utils/causal.py" in reached


def test_the_import_graph_is_transitive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """笔记本间接导入的模块也属于覆盖范围。

    若只扫描一层，对于经由 `case_studies/research/` 间接访问 `causal.py` 的笔记本，
    就会完全漏掉该文件；大多数笔记本正是通过此路径访问它。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    (tmp_path / "leaf.py").write_text("VALUE = 1\n")
    (tmp_path / "middle.py").write_text("import leaf\n")
    entry = tmp_path / "entry.py"
    entry.write_text("import middle\n")

    reached = {p.name for p in repo_local_sources(entry)}

    assert reached == {"middle.py", "leaf.py"}


def test_a_module_imported_by_name_from_a_package_is_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """`from case_studies.utils import causal` 会在 alias 中指定模块。

    在这种写法中，`node.module` 是 package；若只解析它，会找到 `__init__.py` 后就停止，
    没有到达真正发生变化的文件。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "causal.py").write_text("EFFECT = 1\n")
    entry = tmp_path / "entry.py"
    entry.write_text("from pkg import causal\n")

    reached = {p.relative_to(tmp_path).as_posix() for p in repo_local_sources(entry)}

    assert "pkg/causal.py" in reached


def test_an_installed_package_is_not_repo_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """第三方依赖的版本由 uv.lock 和 check_env_matches_lock 负责管理。"""
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    entry = tmp_path / "entry.py"
    entry.write_text("import json\nimport numpy as np\nfrom pathlib import Path\n")

    assert repo_local_sources(entry) == []


def test_moving_a_module_is_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """摘要以路径和内容共同作为键。

    位于不同路径的两个文件即使字节完全相同，也不属于同一导入图；若重命名改变了笔记本解析到的文件，
    摘要就必须体现出来。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    (tmp_path / "helper.py").write_text("VALUE = 1\n")
    entry = tmp_path / "entry.py"
    entry.write_text("import helper\n")
    before = library_digest(entry)

    (tmp_path / "helper.py").rename(tmp_path / "renamed.py")
    entry.write_text("import renamed\n")

    assert library_digest(entry) != before


def test_a_notebook_with_no_repo_imports_still_has_a_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """ "No repo-local imports”（没有仓库本地导入）和 "not recorded”（未记录）不能被视为同一状态。"""
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    entry = tmp_path / "entry.py"
    entry.write_text("import json\n")

    assert library_digest(entry)


# -----------------------------------------------------------------------------
# 门控
# -----------------------------------------------------------------------------


def _seed_stamped_pair(root: Path, source: str = "print(1)\n") -> tuple[Path, Path]:
    py = root / "nb.py"
    py.write_text(f"# %%\n{source}")
    nb_path = root / "nb.ipynb"
    nb_path.write_text(json.dumps(_notebook([_code_cell(source, [_stream("1\n")])])))
    stamp_notebook(nb_path, executor="test", parameters={})
    return py, nb_path


def test_replacing_the_outputs_fails_the_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """带有 stamp 的笔记本中保存着并非由该笔记本运行生成的输出。

    这就是 `--execute --inplace` 导致的问题：stamp 声称笔记本运行过，`.py` 未改动所以过期检查通过，
    但图形仍属于上一次运行。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])
    _, nb_path = _seed_stamped_pair(tmp_path)
    assert check_all().outputs_changed == []

    nb = json.loads(nb_path.read_text())
    nb["cells"][0]["outputs"] = [_stream("999\n")]
    nb_path.write_text(json.dumps(nb))

    result = check_all()
    assert result.outputs_changed == ["nb.ipynb"]
    assert result.stale == [], "the .py is untouched, which is the whole problem"


def test_moving_an_imported_module_is_reported_but_does_not_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """#917 自身的处理顺序：报告并打印代码库漂移，但不据此判失败。"""
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])
    (tmp_path / "helper.py").write_text("EFFECT = 1\n")
    _seed_stamped_pair(tmp_path, source="import helper\nprint(helper.EFFECT)\n")
    assert check_all().library_drift == []

    (tmp_path / "helper.py").write_text("EFFECT = 2\n")

    result = check_all()
    assert result.library_drift == ["nb.ipynb"]
    assert result.outputs_changed == [], "the stored outputs are untouched"
    assert result.stale == [], "and so is the .py"


def test_a_stamp_predating_the_digests_is_counted_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """本次修改前写入的所有 stamp 都缺少这两个字段。

    若让它们失败，所有分支都会同时变红，但它们并没有这种缺陷。计数可以让回填进度保持可见。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])
    _, nb_path = _seed_stamped_pair(tmp_path)

    nb = json.loads(nb_path.read_text())
    stamp = nb["metadata"][notebook_provenance.STAMP_KEY]
    del stamp["outputs_digest"]
    del stamp["library_digest"]
    nb["cells"][0]["outputs"] = [_stream("anything at all\n")]
    nb_path.write_text(json.dumps(nb))

    result = check_all()
    assert result.undigested == ["nb.ipynb"]
    assert result.outputs_changed == []
    assert result.library_drift == []


def test_stamping_records_both_digests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    _, nb_path = _seed_stamped_pair(tmp_path)

    stamp = json.loads(nb_path.read_text())["metadata"][notebook_provenance.STAMP_KEY]

    assert stamp["outputs_digest"] and stamp["library_digest"]


def test_folding_prose_in_keeps_the_outputs_digest_valid(tmp_path: Path, monkeypatch):
    """`sync-prose` 必须继续免费，这正是它存在的全部理由。

    它会重写 `source_py_blob` 并保留已执行的输出。如果输出摘要因此失效，每次合并 prose 都会被报告为结果变化，
    仓库中成本最低的修正也会再次要求重跑——而这正是 sync-prose 要消除的成本。
    """
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(notebook_provenance, "iter_notebooks", lambda: [tmp_path / "nb.ipynb"])

    py = tmp_path / "nb.py"
    py.write_text("# %% [markdown]\n# A paragraph.\n\n# %%\nprint(1)\n")
    subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--output", "nb.ipynb", "nb.py"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    nb_path = tmp_path / "nb.ipynb"
    nb = json.loads(nb_path.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = 1
            cell["outputs"] = [_stream("1\n")]
    nb_path.write_text(json.dumps(nb, indent=1) + "\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    stamp_notebook(nb_path, executor="test", parameters={})
    assert check_all().outputs_changed == []

    py.write_text(
        "# %% [markdown]\n# A rewritten paragraph, and a second sentence.\n\n# %%\nprint(1)\n"
    )
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    notebook_provenance.sync_prose(nb_path)

    result = check_all()
    assert result.outputs_changed == []
    assert result.stale == [], "sync-prose re-points the blob, so nothing is stale"


# -----------------------------------------------------------------------------
# 摘要存在的目的：这是唯一能由 stamp 检出的失败
# -----------------------------------------------------------------------------


def test_stamping_a_run_that_never_wrote_the_notebook_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """在 `nohup ... &` 下运行 `--execute --inplace`，会以 0 退出但不重写文件。

    摘要根据写入 stamp 时磁盘上的内容计算；因此一旦这样的 stamp 被写入，之后所有检查都会与它自身一致，
    不再有可供比对的差异。这项拒绝是唯一还能看见该状态的地方：源码已经变化，但输出完全是上一次运行的。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    py, nb_path = _seed_stamped_pair(tmp_path)

    py.write_text("# %%\nprint(2)\n")
    with pytest.raises(SystemExit) as exc:
        stamp_notebook(nb_path, executor="test", parameters={})

    assert "never wrote this file" in str(exc.value)


def test_a_refusal_about_a_notebook_outside_the_repo_prints_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """三类拒绝都要指出笔记本；而笔记本也可能不在 REPO_ROOT 下。

    对根目录之外的路径调用 `relative_to` 会引发异常，因此最需要看到提示的调用方——被拒绝的笔记本调用方——
    得到的却是错误处理路径抛出的 `ValueError` traceback，而不是拒绝说明。`clear` 已有针对这一情况的局部
    `try`/`except`，说明问题确实发生过，而非仅有可能发生。只要笔记本在其他位置执行，就可能位于工作树之外：
    例如临时副本或 `/tmp` 下的暂存路径。
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path / "repo")
    (tmp_path / "repo").mkdir()

    py = outside / "nb.py"
    py.write_text("# %%\nprint(1)\n")
    nb_path = outside / "nb.ipynb"
    nb_path.write_text(json.dumps(_notebook([_code_cell("print(1)\n", [], execution_count=None)])))

    with pytest.raises(SystemExit) as exc:
        stamp_notebook(nb_path, executor="test", parameters={})

    message = str(exc.value)
    assert "nothing in it was executed" in message
    assert str(nb_path) in message


def test_a_deterministic_notebook_can_say_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """该拒绝基于启发式判断，因此必须允许调用方说明情况。

    源码发生变化但笔记本打印内容确实没有变化，这种情况可能存在；这个例外入口让它成为有人明确作出的声明，
    而非没有任何记录。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    py, nb_path = _seed_stamped_pair(tmp_path)
    py.write_text("# %%\nprint(2)\n")

    stamp = stamp_notebook(nb_path, executor="test", parameters={}, allow_unchanged_outputs=True)

    assert stamp["source_py_blob"] == notebook_provenance.git_blob(py)


def test_re_stamping_unchanged_source_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """用相同 `.py` 重跑并得到相同值，不能说明本次写入有问题。

    若此处触发拒绝，每次为确定性笔记本正常重写 stamp 都会成为错误；这样的检查最终只会被忽视。
    """
    monkeypatch.setattr(notebook_provenance, "REPO_ROOT", tmp_path)
    _, nb_path = _seed_stamped_pair(tmp_path)

    assert stamp_notebook(nb_path, executor="test", parameters={})["outputs_digest"]


# -----------------------------------------------------------------------------
# 摘要不能破坏的两个例外
# -----------------------------------------------------------------------------


def test_correcting_figure_alt_text_does_not_read_as_a_changed_result():
    """`alt_text_only_drift` 会放行仅修改 alt 的 `.py` 改动，但此流程也要求同步修正对应的输出元数据；
    只有“笔记本输出元数据中的每个 alt 都已与其所在单元格中的字面值一致”时，漂移才会被接受。若对 alt 计算哈希，
    就会使该例外原本希望免除成本的修正也失败：重述四句话会让 `nasdaq100_microstructure/04` 耗时 90 分钟并占用 43 GB。
    """

    def figure(alt: str) -> dict:
        return {
            "output_type": "display_data",
            "data": {"image/png": "AAAA"},
            "metadata": {"image/png": {"alt": alt}},
        }

    before = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("A blue line.")])])
    after = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("A rising blue line.")])])

    assert outputs_digest(before) == outputs_digest(after)


def test_the_image_behind_the_alt_text_is_still_hashed():
    """清空 alt 时，不能同时清空它所描述的图形。"""

    def figure(png: str) -> dict:
        return {
            "output_type": "display_data",
            "data": {"image/png": png},
            "metadata": {"image/png": {"alt": "A blue line."}},
        }

    before = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("AAAA")])])
    after = _notebook([_code_cell("show_with_alt(fig, alt)", [figure("BBBB")])])

    assert outputs_digest(before) != outputs_digest(after)


def test_a_package_inside_a_chapter_directory_is_reached():
    """`17_portfolio_construction/deepm/` 是真实 package，通过点分名称导入。

    仅从仓库根目录解析点分名称，会将计算该章节配置权重的代码排除在摘要之外；因此这部分代码发生变化时，
    完全不会产生漂移报告。
    """
    py = REPO_ROOT / "17_portfolio_construction/13_deepm_regime_robust.py"
    if not py.exists():
        pytest.skip("the deepm notebook is not in this tree")

    reached = {p.relative_to(REPO_ROOT).as_posix() for p in repo_local_sources(py)}

    assert "17_portfolio_construction/deepm/model.py" in reached
    assert "17_portfolio_construction/deepm/train.py" in reached
