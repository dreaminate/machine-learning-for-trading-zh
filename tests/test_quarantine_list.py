"""隔离清单中的每个条目都必须指向实际存在的内容。

`test-unit` 会运行 `pytest tests/`，并排除 `.github/ci/unit-test-quarantine.txt` 中列出的内容。执行排除的目的就在于此：未写入清单的文件仍受门控，因此门控会跟随测试目录，而不会与之脱节。

排除逻辑可能静默地以两种方式失效。若条目指向已不存在的路径，就不会排除任何内容；pytest 也不会因 `--ignore` 没有匹配项而报错，因此清单看起来列出了隔离文件，但实际上该文件仍在运行。若文件已改名，清单仍显示旧文件已隔离，而替代文件却绕过了门控。若测试函数已改名，也会出现同样情况。两种情况下都不会发生错误；清单只是停止描述实际状态，这正是此前枚举式清单过时的方式。

因此，每个条目都必须能够解析，否则检查失败。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

# 路径相对于本文件，而非当前工作目录。工作流步骤从仓库根目录读取清单；本模块早期版本也曾如此处理，因此从其他目录运行
# `pytest tests/test_quarantine_list.py` 会导致测试收集失败，而非触发下方断言所描述的错误。
REPO_ROOT = Path(__file__).resolve().parent.parent
QUARANTINE = REPO_ROOT / ".github/ci/unit-test-quarantine.txt"


def _raw_lines() -> list[str]:
    return QUARANTINE.read_text().splitlines() if QUARANTINE.is_file() else []


def _entries() -> list[str]:
    """按照工作流步骤的方式解析清单，包括行尾注释。"""
    out = []
    for line in _raw_lines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            out.append(entry)
    return out


RAW_LINES = _raw_lines()
ENTRIES = _entries()


def test_the_parser_sees_every_line_that_names_a_path() -> None:
    """检查门控本身，但不固定清单长度。

    数量阈值会将合理的缩短误判为解析器故障：torch 区块占当前 25 个条目，且预期会移除；这样清理工作会被错误的解析器报错标红。真正需要保护的是解析器不能漏掉文件中写出的条目行，因此应将解析结果与独立统计的 `.py` 路径行数比较。
    """
    assert QUARANTINE.is_file(), f"{QUARANTINE} is missing; the workflow step reads it by path"
    assert ENTRIES, f"{QUARANTINE} parsed to nothing; every check below would pass vacuously"
    naming_a_path = [line for line in RAW_LINES if ".py" in line.split("#", 1)[0]]
    assert len(ENTRIES) == len(naming_a_path), (
        f"{len(naming_a_path)} lines in {QUARANTINE} name a .py path but the parser "
        f"produced {len(ENTRIES)} entries; the two have diverged and whatever it "
        "dropped is running ungated"
    )


@pytest.mark.parametrize("entry", ENTRIES, ids=ENTRIES)
def test_every_entry_names_a_file_that_exists(entry: str) -> None:
    path = REPO_ROOT / entry.split("::", 1)[0]
    assert path.is_file(), (
        f"{entry} names {path}, which does not exist. pytest accepts an --ignore or "
        "--deselect that matches nothing, so this entry excludes nothing and the file "
        "it was written for is either gone or running ungated under a new name. Delete "
        "the entry or point it at the current path."
    )


NODEIDS = [e for e in ENTRIES if "::" in e]


@pytest.mark.parametrize("entry", NODEIDS, ids=NODEIDS)
def test_every_deselected_test_is_defined_where_it_says(entry: str) -> None:
    path_part, _, test_name = entry.partition("::")
    path = REPO_ROOT / path_part
    if not path.is_file():
        pytest.skip("covered by test_every_entry_names_a_file_that_exists")
    # 使用原始函数名称，不带参数化后缀：对裸函数名使用 --deselect 会移除参数化测试的所有案例；test_model_notebook 即采用此方式排除。
    wanted = test_name.split("[", 1)[0]
    defined = {
        node.name
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert wanted in defined, (
        f"{entry} deselects {wanted!r}, which {path} does not define. The test was "
        "renamed or removed, so this deselect matches nothing and whatever replaced it "
        "is running."
    )


def test_no_entry_is_both_ignored_and_deselected() -> None:
    """文件级 ignore 会屏蔽其下的所有 nodeid，因此同时使用两者是矛盾的。

    阅读这两个设置时，nodeid 看起来像是正在生效的较窄规则。但实际并非如此：ignore 优先级更高，整个文件都会被排除，这超出了作者写下的范围。
    """
    ignored = {e for e in ENTRIES if "::" not in e}
    overlapping = sorted(e for e in NODEIDS if e.split("::", 1)[0] in ignored)
    assert not overlapping, (
        "these entries deselect a single test in a file that is also ignored whole: "
        f"{overlapping}. The ignore wins. Drop one of the two so the list says what "
        "is actually excluded."
    )


def _section(marker: str) -> list[str]:
    """查找标题中包含 *marker* 的章节下的条目。

    隔离清单中的章节以全宽 `# ---` 分隔线区分，因此某标题会一直作用于其后的条目，直到下一个标题出现。
    """
    # 只有以全宽 `# ---` 分隔线开头的一组注释才是章节标题；较短的注释段是章节内部的条目说明，不得结束章节。标题之后的所有内容都属于该章节，直到下一个标题为止。
    block: list[str] = []
    heading: list[str] | None = None
    mine = False
    for line in RAW_LINES:
        if line.startswith("# ---"):
            # 分隔线会同时出现在标题上方和下方；第二条分隔线不能清除二者之间已收集的文本。
            if heading is None:
                heading = []
            continue
        if line.startswith("#"):
            if heading is not None:
                heading.append(line)
            continue
        entry = line.split("#", 1)[0].strip()
        if not entry:
            continue
        if heading is not None:
            mine = any(marker in h for h in heading)
            heading = None
        if mine:
            block.append(entry)
    return block


def test_the_image_job_runs_exactly_what_is_quarantined_for_it() -> None:
    """这两个清单是在两个文件中记录的同一决策，因此内容必须一致。

    在此处排除某文件意味着将其交由 `test-unit-image` 运行。只有对应作业明确列出同一文件，才能确保这一点；若两侧清单不一致，就无法互相发现：作业清单移除该文件后，它会悄然无处运行；隔离清单移除该文件后，它又会因 test-unit 缺少 torch 而报错。这正是本文件要防范的“排除范围超出预期”问题。
    """
    _assert_section_matches_job(
        "modelling environment", "  test-unit-image:", "\n  test-chapters:", exclusive=True
    )


def test_the_data_job_runs_exactly_what_is_quarantined_for_it() -> None:
    """检查同一决策，适用于依赖测试数据检出的章节。

    此检查对该章节比对镜像章节更重要。2026-08-24 至 2026-09-03 期间，该章节有三个文件从 `test-unit` 中排除，却没有任何作业声明会运行它们；而包含所需数据集的 `test-unit-data` 也未列出这些文件，因此它们根本没有运行。这正是整套排除逻辑要解决的清单缺陷，只是它又在下一层复发了，因为排除另一侧的作业仍然使用手写枚举。
    """
    _assert_section_matches_job(
        "Needs a dataset", "  test-unit-data:", "\n  test-unit-image:", exclusive=False
    )


def _assert_section_matches_job(
    marker: str, job_header: str, next_header: str, *, exclusive: bool
) -> None:
    """隔离章节排除的每个测试，都必须由负责运行它的作业列出。

    只有两个清单一致，才能确保“此处排除、彼处运行”；若作业清单中漏掉某文件，隔离清单无法发现，它会悄然无处运行。这正是本文件要捕获的“排除范围超出预期”问题。

    ``exclusive`` 是另一种情况，两个章节的处理方式不同。若未隔离建模环境相关文件，`test-unit` 会在导入时直接报错，因此镜像作业所运行而清单未排除的文件，会导致 `test-unit` 失败；这两侧必须双向一致。依赖数据的文件则能正常收集并*跳过*，所以 `test-unit-data` 可以合理地运行仍在扫描列表中的文件，其中作业一直运行的两个文件正是如此。若要求两侧完全相同，就必须将它们隔离，从而失去当前仍能执行的收集阶段。

    作业中的 `--deselect` 有意不计入。隔离文件说明 `test-unit` 不运行哪些测试；若其他作业运行某文件时再对其中个别测试使用 deselect，则由该作业自行决定，并在对应工作流中说明理由。
    """
    quarantined = set(_section(marker))
    assert quarantined, f"the {marker!r} section of the quarantine file is empty"

    workflow = (REPO_ROOT / ".github/workflows/test.yml").read_text()
    _, _, after = workflow.partition(job_header)
    job, _, _ = after.partition(next_header)
    assert job, f"no {job_header.strip()} job in .github/workflows/test.yml"
    in_job = {
        token
        for line in job.splitlines()
        for token in [line.strip().rstrip("\\").strip()]
        if token.startswith("tests/") and ".py" in token
    }

    assert not (quarantined - in_job), (
        f"the quarantine's {marker!r} section excludes these from test-unit and the "
        f"{job_header.strip()} job does not run them, so they run in no job at all: "
        f"{sorted(quarantined - in_job)}"
    )
    if exclusive:
        assert not (in_job - quarantined), (
            f"the {job_header.strip()} job runs these and the quarantine's {marker!r} "
            f"section does not exclude them, so test-unit collects them too and goes "
            f"red on the import: {sorted(in_job - quarantined)}"
        )
