"""检查已提交笔记本向读者暴露的内容。

已提交的 ``.ipynb`` 曾让读者遇到五类卫生问题：

* 在单元格输出和 papermill 元数据中写入特定机器的绝对路径，例如 ``/home/<user>/...``，以及位于 ``/tmp`` 下的临时根目录；
* papermill 为每个单元格写入空的 ``tags: []``，使笔记本与 jupytext 配对的 ``.py`` 不再同步，并导致 JupyterLab 拒绝打开它（公开问题 #372）；
* plotly 图形被序列化为单独的 ``application/json`` 数据，而没有 ``image/png``（也没有 ``text/html``）兄弟项，因此 GitHub 的笔记本查看器无法渲染：读者看到的是折叠的 JSON 树，而非图表。使用 ``PLOTLY_RENDERER=json``（无头/CI 执行方案）而不是默认的 ``plotly_mimetype+png`` renderer 执行笔记本时会出现这种情况；
* 上述清理器破坏了图形：它从 base64 PNG 数据中偶然删掉 ``/app/``，导致编码无法再解码；
* 图形下方的 stderr 块提示笔记本覆盖了仓库自己的图形设置——可能是布局引擎 ``matplotlibrc`` 设置，也可能是显示路径 ``utils.style`` 提供。读者本该看到图注的位置，却看到一条关于仓库内部机制的警告。

每项测试都会扫描所有受版本控制的 ``.ipynb``，并指出负责修复它的脚本。
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

from sanitize_notebook_paths import (  # noqa: E402
    BINARY_MIME,
    _iter_notebooks,
    iter_committed_notebooks,
    sanitize_notebook,
    sanitize_text,
)
from strip_empty_cell_tags import paired_py_has_fossil, strip_text  # noqa: E402


def test_strip_empty_cell_tags_handles_a_metadata_only_tag():
    raw = '{\n "metadata": {\n  "tags": []\n },\n "source": []\n}\n'
    cleaned, count = strip_text(raw)
    assert count == 1
    assert '"tags"' not in cleaned


def test_no_machine_specific_paths_in_committed_notebooks() -> None:
    """只检查输出和元数据。`source` 中的路径可能会影响运行。

    若笔记本源码中也含有泄漏路径，同样应计入。清理器会跳过它们而非改写，因此若计数时将其排除，读者显然能在
    已提交输出中看到泄漏，而门控却会报告仓库干净。工具拒绝自动修复某项内容，并不等于没有内容需要修复。
    """
    offenders: list[str] = []
    for nb in iter_committed_notebooks():
        raw = nb.read_text(encoding="utf-8")
        _, n, skipped = sanitize_notebook(raw)
        if n or skipped:
            note = f"{n}" + (f", {len(skipped)} the sanitizer cannot rewrite" if skipped else "")
            offenders.append(f"{nb.relative_to(REPO_ROOT)} ({note})")
    assert not offenders, (
        "Notebooks leak machine-specific absolute paths in their committed "
        "outputs/metadata. Run `uv run python .github/scripts/sanitize_notebook_paths.py` "
        "to fix; a leak it reports as unrewritable has to be removed by hand or by "
        "re-executing the notebook:\n  " + "\n  ".join(offenders)
    )


def test_a_scratch_root_under_tmp_is_rewritten() -> None:
    """agent scratchpad 和从 /tmp 执行的暂存笔记本都属于泄漏。"""
    scratchpad = (
        "/tmp/claude-1000/-home-someone-ml4t-agents/"
        "adaaf42e-c336-4616-bea6-f139792daf17/scratchpad/nb.ipynb"
    )
    assert sanitize_text(scratchpad)[0] == "~/scratch/nb.ipynb"
    assert sanitize_text("/tmp/dpgan_final_out.ipynb")[0] == "~/scratch/dpgan_final_out.ipynb"


def test_the_documented_test_output_directory_is_not_rewritten() -> None:
    """`/tmp/ml4t-test-output` 是真实配置，不是某台机器专属的目录布局。

    `AGENTS.md`（"Output isolation"）要求测试写入该目录，因此笔记本打印它是在告诉读者输出写到了哪里。改写它会
    重复原始文本清理器对 `02_financial_data_universe/16_provider_comparison` 中 `/app` 挂载路径犯下的错误。
    """
    for path in (
        "/tmp/ml4t-test-output/ch04_kalshi/kalshi_features.parquet",
        "/tmp/ml4t-test-output-ch15/ch15_momentum_causal_trading/artifacts.json",
    ):
        assert sanitize_text(path) == (path, 0)


def test_an_ipython_cell_path_is_not_rewritten() -> None:
    """`/tmp/ipykernel_<pid>/<hash>.py` 是 IPython 在任何 kernel 中为单元格命名的路径。

    它包含的是进程 id，而非用户名或目录布局；该路径会出现在 traceback 和警告中，行号也很重要。改写根目录会
    破坏读者可能需要追踪的位置。
    """
    frame = "/tmp/ipykernel_790523/2252327757.py:76: FutureWarning"
    assert sanitize_text(frame) == (frame, 0)


def test_an_already_rewritten_path_is_not_rewritten_again() -> None:
    """`/tmp` 规则匹配文件系统根目录，而非任意位置的 `tmp` 片段。

    `/home/<user>/` 规则会留下 `~/.claude/jobs/<id>/tmp/run.ipynb`。未锚定的 `/tmp/` 规则会在路径中间再插入一个 `~`，
    因此规则需要带有 lookbehind。
    """
    nested = "~/.claude/jobs/7c96381e/tmp/dpgan_final_out.ipynb"
    assert sanitize_text(nested) == (nested, 0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 绝对路径写法，由全新渲染产生。
        ("/home/stefan/ml4t/public-teach-e/10_text/out.parquet", "10_text/out.parquet"),
        ("/Users/reader/ml4t/public-demo/out.parquet", "out.parquet"),
        ("/Users/reader/ml4t/code/data/prices.parquet", "data/prices.parquet"),
        (
            "/home/runner/ml4t/public/16_strategy_simulation/fig.png",
            "16_strategy_simulation/fig.png",
        ),
        # `~/` 写法：自从引入 worktree 后，通用的 `~/ml4t/` 规则一直会生成这种形式，
        # 但下游检查无法识别它。
        ("~/ml4t/public-s6-us_equities_panel/out.parquet", "out.parquet"),
        (
            "~/ml4t/public/16_strategy_simulation/output/fig.png",
            "16_strategy_simulation/output/fig.png",
        ),
        ("~/ml4t/public-teach-b6/a/b.csv", "a/b.csv"),
        ("Saved summary to: ~/ml4t/public-gpu-flags/x.parquet", "Saved summary to: x.parquet"),
    ],
)
def test_a_worktree_root_is_rewritten_in_both_spellings(text: str, expected: str) -> None:
    """worktree 是仓库根目录，因此其中的路径应是相对仓库的路径。

    此处关键在于第二种写法。通用规则 `/home/[^/]+/ml4t/` 会将第一种路径改为 `~/ml4t/public-teach-e/x`，而本模块的
    CI 检查和 `nbcheck` 都无法匹配它——二者只查找 `/home/` 形式。因此，在负责移除泄漏的工具运行之前，泄漏还可被检测；
    工具运行后反而无法检测。
    """
    assert sanitize_text(text) == (expected, 1)


@pytest.mark.parametrize(
    "text",
    [
        # `public` 必须是完整的路径片段；仅用 `public[^/]*` 会误匹配此路径。
        "~/ml4t/publications/paper.pdf",
        # 它是 worktree 的同级目录，而非 worktree 本身。
        "~/ml4t/case_studies/etfs/run_log/registry.db",
        "~/ml4t/",
        # 路径末尾没有斜线，因此它不是路径前缀，无内容可删除。
        "~/ml4t/public",
        "the public filings dataset",
    ],
)
def test_a_worktree_rule_does_not_eat_its_neighbours(text: str) -> None:
    assert sanitize_text(text) == (text, 0)


def test_the_sanitizer_reports_a_string_it_cannot_safely_rewrite() -> None:
    """若泄漏路径同时出现在源码中，则跳过改写，并指出该路径。

    直接编辑原始文本才能让 diff 仅包含被替换的路径；但这也使同时出现在源码与输出中的字符串变得难以判断。安全做法是
    跳过并报告，而非静默不报。
    """
    shared = "/home/someone/ml4t/code/data/prices.parquet"
    raw = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": [f'pl.read_parquet("{shared}")'],
                    "outputs": [{"output_type": "stream", "text": [shared]}],
                }
            ],
            "metadata": {},
        }
    )

    new, replaced, skipped = sanitize_notebook(raw)

    assert skipped == [shared]
    assert replaced == 0
    assert new == raw


def test_the_sanitizer_leaves_an_image_payload_alone_when_it_encodes_app() -> None:
    """base64 内容可能偶然包含 ``/app/``，删除它会破坏图形。

    夹具依据实际受损的数据构造：``case_studies/etfs/05_evaluation`` 的第 33 个单元格包含一个 244,684 字符的 PNG，
    其中偶然带有一个 ``/app/``。删除后剩下 244,679 个字符，不是 4 的倍数，无法解码。没有任何异常抛出，页面只是显示
    破损图像。头部是有效 PNG，因此运行前数据有效；填充长度也经过选择，使总长度能被 4 整除。
    """
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()
    payload = png + "/app/" + "A" * 7
    assert len(payload) % 4 == 0
    base64.b64decode(payload, validate=True)

    raw = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["fig.show()"],
                    "outputs": [
                        {
                            "output_type": "display_data",
                            "data": {"image/png": payload, "text/plain": ["/app/figure.py"]},
                            "metadata": {},
                        }
                    ],
                }
            ],
            "metadata": {},
        }
    )

    new, replaced, skipped = sanitize_notebook(raw)

    assert skipped == []
    # text/plain 兄弟项是真实容器路径，仍应改写。
    assert replaced == 1
    rewritten = json.loads(new)["cells"][0]["outputs"][0]["data"]
    assert rewritten["text/plain"] == ["figure.py"]
    assert rewritten["image/png"] == payload
    base64.b64decode(rewritten["image/png"], validate=True)


def test_the_sanitizer_leaves_an_image_payload_alone_when_it_encodes_tmp() -> None:
    """由于同一字符集，`/tmp` 规则面临与 `/app/` 相同的风险。

    `t`、`m` 和 `p` 与 `a`、`p` 一样都是 base64 字符；文件系统根目录的 lookbehind 也无济于事：`+` 和 `/` 都属于该字符集，
    也都满足 lookbehind。因此 `/tmp/` 与 `/app/` 一样，可能偶然出现在长数据块中；若将它改写为 `~/scratch/`，就会像删除五个字符
    一样破坏图像。真正起作用的是 MIME 筛选，而非锚定规则；因此需要单独固定这一行为，不能仅凭 `/app/` 的测试推断。
    """
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()
    payload = png + "A+/tmp/dpgan" + "A" * 4
    assert len(payload) % 4 == 0
    base64.b64decode(payload, validate=True)
    # 同一字符串若位于数据块之外就是泄漏，因此规则仍会处理它。
    assert sanitize_text("/tmp/dpgan")[1] == 1

    raw = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["fig.show()"],
                    "outputs": [
                        {
                            "output_type": "display_data",
                            "data": {"image/png": payload, "text/plain": ["/tmp/dpgan.ipynb"]},
                            "metadata": {},
                        }
                    ],
                }
            ],
            "metadata": {},
        }
    )

    new, replaced, skipped = sanitize_notebook(raw)

    assert skipped == []
    assert replaced == 1
    rewritten = json.loads(new)["cells"][0]["outputs"][0]["data"]
    assert rewritten["text/plain"] == ["~/scratch/dpgan.ipynb"]
    assert rewritten["image/png"] == payload
    base64.b64decode(rewritten["image/png"], validate=True)


def test_no_committed_notebook_carries_an_image_that_stopped_decoding() -> None:
    """上方规则造成的损坏可以检测，因此应对此进行检查。"""
    broken: list[str] = []
    for nb in iter_committed_notebooks():
        parsed = json.loads(nb.read_text(encoding="utf-8"))
        for index, cell in enumerate(parsed.get("cells", [])):
            for output in cell.get("outputs", []):
                for mime, value in (output.get("data") or {}).items():
                    if mime not in BINARY_MIME:
                        continue
                    text = value if isinstance(value, str) else "".join(value)
                    try:
                        base64.b64decode(text, validate=True)
                    except (binascii.Error, ValueError):
                        broken.append(f"{nb.relative_to(REPO_ROOT)} cell {index} {mime}")
    assert not broken, (
        f"{len(broken)} committed image payload(s) no longer decode: {broken[:5]}. "
        "Re-run the notebook; the payload cannot be repaired in place."
    )


# 仍保留空标签残留的笔记本清单。案例研究发布时，此清单被清空：原先每个条目都是代码仓库中的制品，
# 发布版笔记本并不包含它们，因此清单一次性清空，而非逐项缩减。清单只能缩小，下方第二项测试会对此进行约束。
KNOWN_DESYNCED: frozenset[str] = frozenset()


def _empty_tag_offenders() -> dict[str, int]:
    """记录配对 .py 中缺少空标签的笔记本，键为 {relative path: count}。"""
    out: dict[str, int] = {}
    for nb in iter_committed_notebooks():
        if paired_py_has_fossil(nb):
            continue  # 两侧一致；若只清理其中一侧，反而会破坏配对
        _, n = strip_text(nb.read_text(encoding="utf-8"))
        if n:
            out[str(nb.relative_to(REPO_ROOT))] = n
    return out


def test_no_empty_cell_tags_in_committed_notebooks() -> None:
    """空的 `tags: []` 会使笔记本与配对 .py 不同步，导致 JupyterLab 无法打开。"""
    offenders = [f"{p} ({n})" for p, n in _empty_tag_offenders().items() if p not in KNOWN_DESYNCED]
    assert not offenders, (
        "Notebooks carry empty `tags: []` cell metadata their paired .py lacks, so "
        "JupyterLab shows a 'File Load Error' instead of the notebook (cf. public "
        "#372). Run `uv run python .github/scripts/strip_empty_cell_tags.py` to fix:\n  "
        + "\n  ".join(offenders)
    )


def test_known_desynced_list_has_no_stale_entries() -> None:
    """清理清单只能缩小：已修复的笔记本必须从清单中移除。

    笔记本文件缺失的条目会被忽略，不算过期：此文件也镜像到公开仓库，而那里只包含部分案例研究。
    """
    offenders = _empty_tag_offenders()
    stale = sorted(e for e in KNOWN_DESYNCED - set(offenders) if (REPO_ROOT / e).exists())
    assert not stale, (
        "These notebooks are listed in KNOWN_DESYNCED but are now clean. Remove them "
        "from the list in this file so it cannot silently mask a regression:\n  "
        + "\n  ".join(stale)
    )


# 这些笔记本的已提交输出将 plotly 图形作为单独的 `application/json` 数据，且没有 `image/png`/`text/html` 兄弟项，
# 因此 GitHub 显示的是 JSON 树而非图表。它们均在 `PLOTLY_RENDERER=json` 下执行；修复方法是在文档所述环境中使用
# 使用默认 renderer 重新执行（`utils.__init__` 设置 `plotly_mimetype+png`；所有相关环境，包括 benchmark 镜像，都安装了 kaleido），
# 以生成 GitHub 需要的 `image/png`。清单只能缩小，下方配套测试会对此进行约束。当前清单为空，因此每本已提交笔记本都能渲染。
KNOWN_UNRENDERABLE: frozenset[str] = frozenset()


def _is_plotly_figure_spec(payload: object) -> bool:
    """序列化为 JSON 的 plotly 图形，是一个带有 `data` 和 `layout` 的字典。"""
    return isinstance(payload, dict) and "data" in payload and "layout" in payload


def _unrenderable_plotly_offenders() -> dict[str, int]:
    """记录 GitHub 无法渲染的 plotly 图形，键为 {relative path: figure count}。

    若图形输出是 plotly 图形（`application/json` 下含有 `data`+`layout` 的 spec，或 `application/vnd.plotly.v1+json` mime），
    且没有可用作回退的 `image/png` 或 `text/html` 兄弟项，就无法渲染。
    """
    out: dict[str, int] = {}
    for nb_path in iter_committed_notebooks():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        count = 0
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                if "image/png" in data or "text/html" in data:
                    continue
                is_plotly = "application/vnd.plotly.v1+json" in data or _is_plotly_figure_spec(
                    data.get("application/json")
                )
                if is_plotly:
                    count += 1
        if count:
            out[str(nb_path.relative_to(REPO_ROOT))] = count
    return out


def test_no_unrenderable_plotly_figures_in_committed_notebooks() -> None:
    """以单独 `application/json` 数据保存的 Plotly 图形无法在 GitHub 上渲染。"""
    offenders = [
        f"{p} ({n})"
        for p, n in _unrenderable_plotly_offenders().items()
        if p not in KNOWN_UNRENDERABLE
    ]
    assert not offenders, (
        "Notebooks commit plotly figures as a bare `application/json` payload with "
        "no `image/png`, so GitHub renders a JSON tree instead of the chart. Re-execute "
        "the notebook in its documented environment with the DEFAULT plotly renderer "
        "(do NOT set `PLOTLY_RENDERER=json`), which emits the `image/png` via kaleido:\n  "
        + "\n  ".join(offenders)
    )


def test_known_unrenderable_list_has_no_stale_entries() -> None:
    """清理清单只能缩小：已修复的笔记本必须从清单中移除。

    笔记本文件缺失的条目会被忽略，不算过期：此文件也镜像到公开仓库，而那里只包含部分案例研究。
    """
    offenders = _unrenderable_plotly_offenders()
    stale = sorted(e for e in KNOWN_UNRENDERABLE - set(offenders) if (REPO_ROOT / e).exists())
    assert not stale, (
        "These notebooks are listed in KNOWN_UNRENDERABLE but their plotly figures now "
        "render. Remove them from the list in this file so it cannot silently mask a "
        "regression:\n  " + "\n  ".join(stale)
    )


# 笔记本与仓库图形设置冲突且未能覆盖它时，matplotlib 会报告以下三类信息。它们都是维护性提示，不涉及科学内容：
# 没有一项能向读者说明数据，且每项都会在本该放置图注的图形下方显示为 stderr 块。
#
# 明确不要求“渲染结果中没有 stderr”。ConvergenceWarning、除零导致的 RuntimeWarning、ARCH 插值提示，是拟合模型说明
# 自身未收敛的唯一渠道；带有 stderr 块的 48 本笔记本中，有 34 本包含其中一类警告。若检查器也将它们拦下，就会迫使作者重新使用
# `warnings.filterwarnings("ignore")`，而前言规范的收窄正是为了消除这种缺陷。
HOUSE_FIGURE_WARNINGS = (
    # 在全局 `figure.constrained_layout.use: True` 设置下调用 `fig.tight_layout()`。
    "The figure layout has changed to tight",
    # 在同一设置下调用 `fig.subplots_adjust()`——会发出警告并丢弃间距设置。
    "incompatible with subplots_adjust",
    # 单独调用 `fig.show()`，而不是 `show_with_alt(fig, alt)`。
    "FigureCanvasAgg is non-interactive",
)

# 这些笔记本的已提交输出中已包含此类提示。下次移除违规调用并重新执行笔记本后，就应从清单中移除此项——移除调用属于代码单元格改动，
# 因此需要一次运行；应并入笔记本原本就需要进行的运行，而不是单独安排。清单只能缩小，下方配套测试会对此进行约束。
KNOWN_HOUSE_FIGURE_WARNINGS = frozenset(
    {
        "23_knowledge_graphs/02_supply_chain_kg_construction_qwen25_rerun.ipynb",
        "23_knowledge_graphs/02_supply_chain_kg_construction_qwen3.ipynb",
        "23_knowledge_graphs/08_8k_event_extraction_qwen3.ipynb",
        "case_studies/fx_pairs/19_strategy_analysis.ipynb",
    }
)


def _house_figure_warning_offenders() -> dict[str, int]:
    """记录渲染结果中带有仓库图形警告的次数，键为 {relative path: occurrence count}。"""
    out: dict[str, int] = {}
    for nb_path in iter_committed_notebooks():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        count = 0
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            for output in cell.get("outputs", []):
                if output.get("output_type") != "stream" or output.get("name") != "stderr":
                    continue
                text = "".join(output.get("text", []))
                count += sum(text.count(sign) for sign in HOUSE_FIGURE_WARNINGS)
        if count:
            out[str(nb_path.relative_to(REPO_ROOT))] = count
    return out


def test_no_house_figure_warnings_in_committed_notebooks() -> None:
    """渲染结果不能告诉读者笔记本覆盖了仓库的图形设置。"""
    offenders = [
        f"{p} ({n})"
        for p, n in _house_figure_warning_offenders().items()
        if p not in KNOWN_HOUSE_FIGURE_WARNINGS
    ]
    assert not offenders, (
        "These committed renders carry a stderr block from a notebook overriding the "
        "repository's figure setup. `matplotlibrc` sets the layout engine for every "
        "figure, so drop the second layout pass (`fig.tight_layout()`, "
        "`fig.subplots_adjust()`) rather than re-laying the figure out; and display "
        "with `show_with_alt(fig, alt)` from `utils.style` rather than a bare "
        "`fig.show()`. Then re-execute:\n  " + "\n  ".join(offenders)
    )


def test_known_house_figure_warning_list_has_no_stale_entries() -> None:
    """清理清单只能缩小：重新执行并修复的笔记本必须从清单中移除。

    笔记本文件缺失的条目会被忽略，不算过期：此文件也镜像到公开仓库，而那里只包含部分案例研究。
    """
    offenders = _house_figure_warning_offenders()
    stale = sorted(
        e for e in KNOWN_HOUSE_FIGURE_WARNINGS - set(offenders) if (REPO_ROOT / e).exists()
    )
    assert not stale, (
        "These notebooks are listed in KNOWN_HOUSE_FIGURE_WARNINGS but their renders are "
        "now clean. Remove them from the list in this file so it cannot silently mask a "
        "regression:\n  " + "\n  ".join(stale)
    )


def test_a_gitignored_staging_notebook_is_out_of_scope(tmp_path, monkeypatch) -> None:
    """Papermill 自己创建的临时文件不会交付给读者。

    每次执行都会在笔记本旁创建 `.<name>.papermill.<pid>.ipynb`，若运行被终止，该文件会残留。它受 gitignore 忽略，且正好包含
    这些检查器所查找的内容；因此，若扫描它，最近运行过笔记本的任意工作副本都会使门控失败，而 CI 新克隆仓库后却会通过。未被忽略的
    未跟踪笔记本即将提交，仍属于检查范围。
    """
    import subprocess

    import sanitize_notebook_paths as sut

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("*.papermill.*.ipynb\n", encoding="utf-8")
    leak = json.dumps({"cells": [], "metadata": {"papermill": {"output_path": "/tmp/x.ipynb"}}})
    (tmp_path / ".08a_ipca.papermill.579074.ipynb").write_text(leak, encoding="utf-8")
    (tmp_path / "16_new_notebook.ipynb").write_text(leak, encoding="utf-8")

    monkeypatch.setattr(sut, "REPO_ROOT", tmp_path)
    found = {p.name for p in sut._iter_notebooks()}

    assert found == {"16_new_notebook.ipynb"}


def test_an_untracked_notebook_is_not_committed_content() -> None:
    """上方四道门控都检查“已提交”内容，因此不能纳入未跟踪文件。

    以前这些门控会扫描整个工作树，因此一个 worktree 中的临时副本或保留副本可能使门控失败；CI 只检出 Git 跟踪的内容，
    同一个文件不会导致 CI 失败。作者会因此看到别人无法复现的失败，而且门控本就不该读取该文件。2026-08-25 在
    `cs6/cme_futures` 测得：`.workspace/preserved/` 下的残留文件使空标签门控失败，而同一提交上的 `test-unit` 通过。

    夹具使用 `indent=1` 写入，这是 nbformat 自身采用的布局，也是唯一能复现该缺陷的格式：`strip_empty_cell_tags.PATTERNS` 中的
    每个模式都要求标签条目后有换行，因此单行 `json.dumps` 虽包含空标签残留，却会统计为 0；基于这种格式编写的测试，无论门控
    扫描范围如何都会通过。

    第一条断言让其余断言具有意义：如果工作树扫描不再发现此文件，它就会失败；第三条则会在撤销“只扫描已跟踪文件”的限制时失败。
    修复脚本有意保留更宽的扫描范围——用户正需要在添加未跟踪笔记本前清理它。
    """
    scratch = REPO_ROOT / f".pytest-untracked-notebook-{os.getpid()}"
    scratch.mkdir(exist_ok=True)
    notebook = scratch / "untracked.ipynb"
    notebook.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "code", "metadata": {"tags": []}, "source": [], "outputs": []}
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    try:
        relative = str(notebook.relative_to(REPO_ROOT))
        assert strip_text(notebook.read_text(encoding="utf-8"))[1] == 1, (
            "the fixture must actually carry the fossil, or the assertions below are vacuous"
        )
        assert notebook in _iter_notebooks(), "the fixing script must still see it"
        assert notebook not in iter_committed_notebooks()
        assert relative not in _empty_tag_offenders()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_a_runners_transient_notebook_is_not_walked(tmp_path, monkeypatch) -> None:
    """`nb-run.sh` 会在笔记本旁写入 `.<stem>.build.<pid>.ipynb`，并在退出时删除。
    全量扫描不能纳入该文件：同一目录中的并发运行可能在扫描与读取之间将其删除；2026-09-08，这曾导致扫描中途终止，
    实际正在运行的笔记本未被清理，但运行仍以 0 退出。"""
    import sanitize_notebook_paths as snp

    chapter = tmp_path / "08_financial_features"
    chapter.mkdir()
    real = chapter / "01_price_volume_features.ipynb"
    real.write_text("{}", encoding="utf-8")
    for transient in (
        ".01_price_volume_features.build.1234.ipynb",
        ".02_microstructure_features.papermill.5678.ipynb",
    ):
        (chapter / transient).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(snp, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(snp, "_ignored_notebooks", lambda: set())

    walked = snp._iter_notebooks()

    assert real in walked
    assert not [p for p in walked if p.name.startswith(".")]


def _top_level_names(source: str) -> set[str]:
    """返回 `source` 在模块级绑定的名称；若无法解析，则返回一个标记。"""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {f"<unparseable: {exc}>"}
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _dropped_marker_offenders() -> dict[str, list[str]]:
    """记录配对 .py 定义、但笔记本代码单元格未定义的名称，键为 {relative path: names}。"""
    out: dict[str, list[str]] = {}
    for nb in iter_committed_notebooks():
        py = nb.with_suffix(".py")
        if not py.exists():
            continue
        py_code = "\n".join(
            line for line in py.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
        )
        cells = json.loads(nb.read_text(encoding="utf-8")).get("cells", [])
        nb_code = "\n".join(
            "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"
        )
        missing = sorted(_top_level_names(py_code) - _top_level_names(nb_code))
        if missing:
            out[str(nb.relative_to(REPO_ROOT))] = missing
    return out


def test_no_committed_notebook_lost_a_cell_marker() -> None:
    """编辑 .py 时若删除 `# %%`，其后的代码就会落入上方的 markdown 单元格。

    正常执行本身会发现此问题——新 kernel 首次使用该名称时会引发 NameError——因此此测试针对的是执行无法发现问题的两个时点。
    一个是编辑期间；否则只能在耗时 20 分钟的运行中途才发现。另一个是完全没有执行的路径：仅修改源码的修复可能在
    `notebook_provenance.py clear` 后提交，而随该提交丢失的标记会未经检查直接进入 main。Jupytext 无论标记是否缺失，
    都能正常往返转换文件；.py 也仍然能解析，因此仓库内没有其他检查能发现它。
    """
    offenders = [f"{p}: {', '.join(names)}" for p, names in _dropped_marker_offenders().items()]
    assert not offenders, (
        "These notebooks' code cells do not define names their paired .py does, which is what "
        "a deleted `# %%` marker looks like - the code is sitting in a markdown cell. Restore "
        "the marker and re-run `uv run jupytext --to ipynb <nb>.py`:\n  " + "\n  ".join(offenders)
    )


def test_the_dropped_marker_check_sees_a_dropped_marker() -> None:
    """除非查询能够找到问题，否则上面的零命中扫描不能证明任何事。"""
    py_source = "# %% [markdown]\n# Some prose.\n\n\ndef helper():\n    return 1\n"
    markdown_only = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": ["Some prose.\n", "\n", "def helper():\n", "    return 1\n"],
                "metadata": {},
            }
        ]
    }
    py_code = "\n".join(line for line in py_source.splitlines() if not line.startswith("#"))
    nb_code = "\n".join(
        "".join(c["source"]) for c in markdown_only["cells"] if c["cell_type"] == "code"
    )
    assert _top_level_names(py_code) - _top_level_names(nb_code) == {"helper"}

    with_marker = {
        "cells": [
            {"cell_type": "markdown", "source": ["Some prose.\n"], "metadata": {}},
            {"cell_type": "code", "source": ["def helper():\n", "    return 1\n"], "metadata": {}},
        ]
    }
    nb_code = "\n".join(
        "".join(c["source"]) for c in with_marker["cells"] if c["cell_type"] == "code"
    )
    assert not _top_level_names(py_code) - _top_level_names(nb_code)
