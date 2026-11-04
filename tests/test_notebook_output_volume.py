"""若单元格输出数以万计的条目，就说明有日志记录器正在向制品写入内容。

`case_studies/etfs/10_dl_tsmixer.ipynb` 有 11.9 MB、441,860 行，按行数是仓库中第二大的笔记本的 4 倍，也是其同案例笔记本 `09_dl_lstm` 的 118 倍。内容并非研究结果：Darts 每经过一个 5 epoch 检查点增量就会新建一个 Lightning trainer；每次创建都会输出 "GPU available"、"TPU available"、"LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES"、litlogger 广告以及一行 "`Trainer.fit` stopped"。8 折、每折 100 个 epoch、每 5 个 epoch 一个检查点，共产生 160 个 trainer；其中一个单元格包含 62,901 条输出。

后果直接影响读者：如此庞大的笔记本无法在 GitHub 上渲染，也无法在 JupyterLab 中打开，因此所属章节完全没有可读制品。

按单元格统计输出条目数，而非统计字节或行数，可以将此问题与正常的大文件区分开来。仓库中按字节数统计最大的两份笔记本体积更大，但主要包含图片，属于内容本身；一张图无论占多少字节，都只算一条输出。2026-08-27 对所有大于 200 KB 的笔记本进行测量：

    62,901  case_studies/etfs/10_dl_tsmixer.ipynb     <- the defect
     5,629  05_synthetic_data/01_timegan.ipynb
     2,068  case_studies/cme_futures/09_dl_lstm.ipynb
       828  case_studies/etfs/09_dl_lstm.ipynb

上限高于全部正常分布且留有余量，因此它会针对单元格中失控的日志记录器报错，而不会误伤正常的大量打印内容。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# 该值比最大的正常输出来源 timegan（5,629）高一个数量级，比缺陷值（62,901）低一个数量级。为了放行某笔记本而提高上限是错误修复；应关闭日志记录器，就像 `darts_forecasting._trainer_kwargs` 已对进度条所做的那样。
MAX_OUTPUTS_PER_CELL = 8_000


def _tracked_notebooks() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "*.ipynb"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return [REPO / name for name in listed]


def _worst_cell(path: Path) -> tuple[int, int]:
    """输出条目最多的单元格的（索引、输出数量）。"""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    counts = [(len(cell.get("outputs", [])), index) for index, cell in enumerate(notebook["cells"])]
    if not counts:
        return (-1, 0)
    count, index = max(counts)
    return (index, count)


@pytest.mark.parametrize("path", _tracked_notebooks(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_no_cell_buries_its_results_in_log_output(path: Path) -> None:
    if not path.exists():
        pytest.skip("tracked but not present in this worktree")
    index, count = _worst_cell(path)
    name = path.relative_to(REPO) if path.is_relative_to(REPO) else path.name
    assert count <= MAX_OUTPUTS_PER_CELL, (
        f"{name} cell {index} carries {count:,} output entries, over the "
        f"{MAX_OUTPUTS_PER_CELL:,} cap. That is a logger writing into the artifact rather than a "
        "result: silence it at the source and re-run, rather than raising the cap."
    )


def test_the_cap_catches_a_logger_loose_in_a_cell(tmp_path: Path) -> None:
    """门控会检查这一类输出形态，而非只针对当前仓库内容。

    对应的笔记本会在同一变更中重新执行，因此本文件合入时，受版本控制的制品应已清理，上述参数化案例也会对所有笔记本通过。若没有此项检查，这种通过状态就无法与从不触发的门控区分。
    """
    path = tmp_path / "noisy.ipynb"
    noisy = {
        "cells": [
            {
                "cell_type": "code",
                "source": [],
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["GPU available\n"]}
                ]
                * (MAX_OUTPUTS_PER_CELL + 1),
            }
        ]
    }
    path.write_text(json.dumps(noisy), encoding="utf-8")
    index, count = _worst_cell(path)
    assert (index, count) == (0, MAX_OUTPUTS_PER_CELL + 1)
    with pytest.raises(AssertionError, match="logger writing into the artifact"):
        test_no_cell_buries_its_results_in_log_output(path)
