"""不影响执行结果的代码修改应能直接合入，同时不得携带任何输出变更。

`sync-prose`、`sync-alt`、`sync-paths` 和 `sync-imports` 都能以机械方式识别各自对应的修改。有些不影响结果的修改无法这样识别，例如从运行参数已决定的保护条件中删除一个合取项，或传递一个不会进入任何已存身份的参数；而在总体已冻结的案例研究中，重新运行会被拒绝，并非只是成本高昂。`sync-inert` 是处理此类修改的通道；本测试固定其可信条件：输出必须与记录运行的输出完全一致，源码确实发生了变化，修改理由必须记录在案，且 `executed_at` 必须保留。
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

REASON = "the removed conjunct was true under this run's own parameters"

PY_BEFORE = """# %% [markdown]
# # A notebook

# %%
WORKSPACE = ""

# %%
CANONICAL = True and not WORKSPACE
print(CANONICAL)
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
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            n += 1
            cell["execution_count"] = n
            cell["outputs"] = [
                {
                    "output_type": "execute_result",
                    "execution_count": n,
                    "data": {"text/plain": ["True"]},
                    "metadata": {},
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


def _stamp(nb_path: Path, py: Path) -> None:
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["metadata"][provenance.STAMP_KEY] = {
        "source_py_blob": provenance.git_blob(py),
        "outputs_digest": provenance.outputs_digest(nb),
        "library_digest": "0" * 12,
        "executed_at": "2026-08-01T00:00:00+00:00",
        "executor": "ml4t-gpu",
        "production": True,
        "parameters": {},
    }
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


def test_an_inert_code_edit_lands_with_its_outputs_and_its_original_run_time(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    before = json.loads(nb_path.read_text())
    n_outputs = sum(len(c.get("outputs", [])) for c in before["cells"])

    py.write_text(PY_BEFORE.replace("True and not WORKSPACE", "True"))
    provenance.sync_inert(nb_path, REASON)

    after = json.loads(nb_path.read_text())
    assert sum(len(c.get("outputs", [])) for c in after["cells"]) == n_outputs
    stamp = after["metadata"][provenance.STAMP_KEY]
    assert stamp["source_py_blob"] == provenance.git_blob(py)
    # 该运行当时由指定执行器完成，并生成这些输出。只有源码发生改变，因此运行记录中的这三项不得重写。
    assert stamp["executed_at"] == "2026-08-01T00:00:00+00:00"
    assert stamp["executor"] == "ml4t-gpu"
    assert stamp["outputs_digest"] == provenance.outputs_digest(after)
    assert stamp["inert_edit"]["reason"] == REASON
    assert stamp["inert_edit"]["previous_source_py_blob"] != stamp["source_py_blob"]
    # 同时确认该修改确实进入了笔记本，而不只存在于 .py 文件中。
    code = "".join("".join(c["source"]) for c in after["cells"] if c["cell_type"] == "code")
    assert "not WORKSPACE" not in code


def test_an_edited_output_cannot_ride_along(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    nb = json.loads(nb_path.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and cell["outputs"]:
            cell["outputs"][0]["data"]["text/plain"] = ["False"]
            break
    nb_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    py.write_text(PY_BEFORE.replace("True and not WORKSPACE", "True"))
    with pytest.raises(SystemExit, match="not the ones the stamp records"):
        provenance.sync_inert(nb_path, REASON)


def test_an_unmoved_source_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    with pytest.raises(SystemExit, match="nothing to fold in"):
        provenance.sync_inert(nb_path, REASON)


def test_a_reason_that_says_nothing_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    _stamp(nb_path, py)
    py.write_text(PY_BEFORE.replace("True and not WORKSPACE", "True"))
    with pytest.raises(SystemExit, match="must say why"):
        provenance.sync_inert(nb_path, "inert")


def test_an_unstamped_notebook_is_refused(repo):
    py, nb_path = _write_pair(repo, PY_BEFORE)
    subprocess.run(["git", "add", py.name], cwd=py.parent, check=True)
    with pytest.raises(SystemExit, match="carries no provenance stamp"):
        provenance.sync_inert(nb_path, REASON)
