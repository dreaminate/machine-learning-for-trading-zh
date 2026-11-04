"""两个笔记本同时运行时，不得写入同一份进度日志。

`run_notebook` 会将单元格级进度写入以 `"w"` 模式打开的文件；此前日志文件仅使用笔记本主文件名作为键。九个案例研究及章节笔记本都包含相同主文件名：`04_model_based_features`、`12_backtest` 和 `05_evaluation`，因此两个窗口运行不同笔记本时会互相截断对方的日志。

2026-08-05，`cs-sp500_options` 执行自身的 `04_model_based_features` 时观察到：日志中记录了 `params={'GARCH_MIN_OBS': 50, 'MAX_SYMBOLS': 5, 'N_RESTARTS': 1}`，这是另一窗口写入的 `tests/overrides.yaml` 中 **etfs** 配置项。

造成的损失不只是日志丢失。`work/2026-08-05-ci-green/PROTOCOL.md` 指出，可通过该文件查看卡住的笔记本运行到哪个单元格，“which is faster than waiting for the traceback”。因此，并发运行时，正在调试卡顿的智能体会读到另一个案例研究的单元格进度。错误却看似合理，比完全缺失更糟。
"""

from __future__ import annotations

import os
from pathlib import Path

from tests.pm_helpers import REPO_ROOT, _progress_log_path


def test_the_same_stem_in_two_case_studies_gets_two_logs():
    """复现实际观察到的日志冲突。"""
    etfs = _progress_log_path(REPO_ROOT / "case_studies/etfs/04_model_based_features.py")
    options = _progress_log_path(
        REPO_ROOT / "case_studies/sp500_options/04_model_based_features.py"
    )

    assert etfs != options


def test_two_panes_running_the_same_notebook_get_two_logs():
    """仅凭路径无法区分两次运行；两个窗口经常会同时运行同一任务。"""
    path = REPO_ROOT / "case_studies/etfs/04_model_based_features.py"

    assert str(os.getpid()) in _progress_log_path(path).name


def test_the_log_still_matches_the_glob_the_tooling_uses():
    """运行手册中使用了 `grep -l FAIL /tmp/ml4t-pm-*.log`，因此该命令必须继续可用。"""
    log = _progress_log_path(REPO_ROOT / "case_studies/etfs/04_model_based_features.py")

    assert log.parent == Path("/tmp")
    assert log.match("ml4t-pm-*.log")


def test_the_name_says_which_notebook_it_is():
    """若读者同时打开多份日志，必须能通过文件名区分它们。"""
    log = _progress_log_path(REPO_ROOT / "case_studies/sp500_options/04_model_based_features.py")

    assert "case_studies_sp500_options_04_model_based_features" in log.name


def test_a_notebook_outside_the_repo_still_gets_a_log(tmp_path: Path):
    """若路径位于仓库外，`relative_to` 会抛出异常；如果这导致日志丢失，那么在有人运行特殊任务时，诊断信息恰好就不可用了。
    """
    log = _progress_log_path(tmp_path / "scratch_notebook.py")

    assert "scratch_notebook" in log.name
    assert log.match("ml4t-pm-*.log")
