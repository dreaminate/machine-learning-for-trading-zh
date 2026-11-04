"""给定 workspace 的 canonical 运行必须在该 workspace 中写入；所有案例研究都如此。

五个案例研究自定义了 ``open_study``（定义于 ``research_workflow.py``），而未使用共享实现，且它们对 workspace 的含义理解不一致。``sp500_options`` 和
``sp500_equity_option_analytics`` 只在 preview 分支读取 workspace：canonical 运行若传入 workspace，会从中读取并返回 ``Study.regenerate``，
而后者会写入已发布的案例目录。二者既不报错，也不警告。2026-09-15，一次针对私有 registry 的演练就以这种方式在已发布的
``sp500_options`` 存储中留下 60 条 allocation 记录和 60 个 artifact 目录，而运行本身的退出状态却称它因 freeze 被拒绝。

这种行为值得用测试固定，而不是仅修复一次：它无声发生、因案例研究而异，下游也无法区分 workspace 运行写入的行与已发布路径写入的行。
本测试检查每个定义了 ``open_study`` 的案例研究是否遵循此约定，因此以后新增的案例也会自动覆盖，无需有人记得再添加一项。
"""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest

# 每个在 research_workflow 中自定义 open_study 的案例研究。共享的
# case_studies.research.open_study 将案例研究作为位置参数传入，并由
# tests/test_research_workspace.py 覆盖；以下五个案例会遮蔽共享实现。
LOCAL_OPEN_STUDY = [
    "cme_futures",
    "crypto_perps_funding",
    "sp500_equity_option_analytics",
    "sp500_options",
    "us_firm_characteristics",
]


def _seed_workspace(workspace: Path, case_study: str) -> Path:
    """写入 `Study.open` 所需的 manifest，使其采用现有目录，而不是复制 release。

    缺少它时，`Study.open` 会运行 `create_experiment`，实际复制 canonical 的 features 和 labels；
    但本测试无需这些数据即可验证该约定，因此可以省下数分钟并避免复制数 GB 的内容。
    """
    target = workspace / case_study
    (target / "config").mkdir(parents=True)
    (target / ".study.json").write_text(
        json.dumps({"schema_version": 1, "case_study": case_study}) + "\n"
    )
    return target


@pytest.mark.parametrize("case_study", LOCAL_OPEN_STUDY)
def test_canonical_with_a_workspace_writes_into_it(case_study, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    workspace = tmp_path / "private"
    target = _seed_workspace(workspace, case_study)

    module = importlib.import_module(f"case_studies.{case_study}.research_workflow")
    study = module.open_study(execution_tier="canonical", workspace=workspace)

    assert study.storage_root("canonical") == target, (
        f"{case_study}.open_study ignored the workspace on a canonical run and would have "
        f"written to {study.storage_root('canonical')}"
    )


def _study_bindings(source: Path) -> list[tuple[int, ast.Call]]:
    """notebook 中每个 ``study = open_study(...)`` 赋值及其所在行号。

    study 这个名称就是约定。九个案例研究共 142 处这样的赋值，另有四处
    ``_workspace_study = open_study(...)``，除此之外没有其他语句会绑定 study。notebook 计算结果并注册时使用 ``study``；
    以下划线开头的名称是次要句柄，会无条件传入 workspace，随后还有显式的 ``storage_root`` 守卫，
    用于拒绝从一个 registry 读取却写入另一个的运行。
    """
    tree = ast.parse(source.read_text(), filename=str(source))
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "study" for t in node.targets):
            continue
        for inner in ast.walk(node.value):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "open_study"
            ):
                calls.append((inner.lineno, inner))
    return calls


NOTEBOOKS_BINDING_A_STUDY = sorted(
    path
    for path in (Path(__file__).resolve().parents[1] / "case_studies").glob("*/[0-9]*.py")
    if _study_bindings(path)
)


@pytest.mark.parametrize(
    "notebook", NOTEBOOKS_BINDING_A_STUDY, ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_every_notebook_decides_where_its_study_writes(notebook: Path) -> None:
    """即使 ``open_study`` 正确，也无法弥补调用处从未传入 workspace 的问题。

    上面的测试覆盖函数，本测试覆盖调用方；二者失败彼此独立。``us_equities_panel`` 通过共享的 ``open_study`` 打开 study，
    传入 workspace 后 canonical 运行会被正确路由，但它的五个 notebook 只在 preview 分支传入了 workspace。2026-09-19，一条 rehearsal lane
    以此方式在已发布存储中登记了五条 allocation 记录、七个 population 和 35 个 artifact 目录，
    并用六十个成员替换了官方 allocation population，其中五十五个从未被计算。

    本测试读取源码而不运行 notebook，因为只有实际执行才能触发该行为，且每个案例研究都要花数小时；
    缺陷也确实位于调用处：preview-tier 测试不会进入的分支缺少了 workspace 关键字参数。
    显式写出 ``workspace=None`` 是一种决定并可通过检查；什么也不写则不是决定。
    """
    missing = [
        lineno
        for lineno, call in _study_bindings(notebook)
        if not any(keyword.arg == "workspace" for keyword in call.keywords)
    ]
    assert not missing, (
        f"{notebook.parent.name}/{notebook.name} binds its study without a workspace at "
        f"line(s) {', '.join(str(n) for n in missing)}. A canonical-tier run that sets one "
        "would read it and write to the published store instead."
    )
