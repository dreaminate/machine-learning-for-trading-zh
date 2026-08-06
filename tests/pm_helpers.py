"""基于 Papermill 的 notebook 执行辅助函数。

主要接口如下：
- run_notebook()：通过 Papermill 执行 .py notebook，并注入参数；
- get_overrides()：从 tests/overrides.yaml 读取逐 notebook 覆盖项；
- collect_chapter_notebooks()：发现各章节目录下的 notebook；
- get_tier() / current_test_tier()：按每次提交、每周或按需运行进行测试分层；
- get_record_mode()：读取 VCR cassette 模式，供步骤 5 使用。

注意：notebook 直接位于章节目录，例如 05_synthetic_data/01_timegan.py，
不放在 code/ 子目录中。

overrides.yaml 中每个 notebook 可配置以下可选字段：
    timeout: int，单元格超时秒数，默认 300；
    parameters: dict，Papermill -p 参数覆盖；
    skip: bool，在 uv 原生运行中强制跳过，Docker 测试忽略；
    skip_reason: str
    requires_import: str | list[str]
    gpu: bool
    long_running: bool
    docker_env: str，仅作说明，例如 "benchmark"；
    tier: "per_commit" | "weekly" | "on_demand"，默认 "per_commit"；
        per_commit 在每次 PR 或 push 时运行 Tests workflow；
        weekly 由 weekly-external 定时 workflow 运行，对应步骤 2；
        on_demand 只在手动触发时运行，例如仅 GPU 的 notebook；
    reruns: int，flaky 重试次数，在步骤 2 接入 pytest-rerunfailures 后生效，默认 0；
    record_mode: "replay" | "rewrite"，VCR cassette 模式，供步骤 5 使用，默认 "replay"。
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parent.parent
OVERRIDES_PATH = REPO_ROOT / "tests" / "overrides.yaml"

# 缓存已读取的覆盖配置
_overrides_cache: dict | None = None

# ---------------------------------------------------------------------------
# 测试层级决定 notebook 在 CI 中的运行时机
# per_commit（默认）：每次 PR 或 push 都触发 Tests workflow
# weekly：仅由每周一 UTC 06:00 的 weekly-external 定时任务触发
# on_demand：仅手动 workflow_dispatch 触发，例如仅 GPU 的 Tier 3
# ---------------------------------------------------------------------------
TIER_PER_COMMIT = "per_commit"
TIER_WEEKLY = "weekly"
TIER_ON_DEMAND = "on_demand"
VALID_TIERS = frozenset({TIER_PER_COMMIT, TIER_WEEKLY, TIER_ON_DEMAND})

# VCR cassette 模式，对应步骤 5 的 pytest-recording
RECORD_REPLAY = "replay"
RECORD_REWRITE = "rewrite"
VALID_RECORD_MODES = frozenset({RECORD_REPLAY, RECORD_REWRITE})


def get_tier(overrides: dict) -> str:
    """返回覆盖配置声明的测试层级，默认为 per_commit。"""
    tier = overrides.get("tier") or TIER_PER_COMMIT
    if tier not in VALID_TIERS:
        raise ValueError(
            f"Invalid tier {tier!r} in overrides — must be one of {sorted(VALID_TIERS)}"
        )
    return tier


def current_test_tier() -> str:
    """返回当前 pytest 运行所针对的测试层级。

    从 ML4T_TEST_TIER 环境变量读取；默认为 per_commit，使未设置该变量的现有 workflow
    保持原行为，即只执行未声明 tier 或 tier=per_commit 的 notebook。
    """
    tier = os.environ.get("ML4T_TEST_TIER") or TIER_PER_COMMIT
    if tier not in VALID_TIERS:
        raise ValueError(f"Invalid ML4T_TEST_TIER={tier!r} — must be one of {sorted(VALID_TIERS)}")
    return tier


def get_reruns(overrides: dict) -> int:
    """返回逐 notebook 的 flaky 重试次数，默认 0。

    步骤 2 接入 pytest-rerunfailures 后，collection hook 会在 N > 0 时添加
    @pytest.mark.flaky(reruns=N)。接入前只解析该值，不执行重试。
    """
    val = overrides.get("reruns", 0)
    if not isinstance(val, int) or val < 0:
        raise ValueError(f"Invalid reruns={val!r} — must be non-negative int")
    return val


def get_record_mode(overrides: dict) -> str:
    """返回 notebook 的 VCR cassette 模式，默认为 replay。"""
    mode = overrides.get("record_mode") or RECORD_REPLAY
    if mode not in VALID_RECORD_MODES:
        raise ValueError(
            f"Invalid record_mode {mode!r} — must be one of {sorted(VALID_RECORD_MODES)}"
        )
    return mode


def get_overrides(notebook_key: str) -> dict:
    """从 tests/overrides.yaml 读取 notebook 参数覆盖。

    参数：
        notebook_key: 相对仓库根目录且不带扩展名的 notebook 路径，
            例如 "05_synthetic_data/02_tailgan_tail_risk"。

    返回：
        可包含 timeout、gpu、parameters 的字典。
    """
    global _overrides_cache
    if _overrides_cache is None:
        if OVERRIDES_PATH.exists():
            with open(OVERRIDES_PATH) as f:
                _overrides_cache = yaml.safe_load(f) or {}
        else:
            _overrides_cache = {}

    return _overrides_cache.get(notebook_key) or {}


def sync_notebook(py_path: Path) -> Path:
    """通过 Jupytext 将 .py notebook 同步为临时 .ipynb。

    写入临时文件，避免覆盖可能含有预执行输出的正式 .ipynb。

    参数：
        py_path: .py 源文件路径。

    返回：
        临时 .ipynb 路径，由调用方负责清理。
    """
    # 写入临时文件，不改正式 .ipynb
    tmp_fd, tmp_path_str = tempfile.mkstemp(suffix=".ipynb", prefix=f"_pm_{py_path.stem}_")
    os.close(tmp_fd)
    tmp_ipynb = Path(tmp_path_str)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupytext",
            "--to",
            "notebook",
            "--set-kernel",
            "python3",
            "--output",
            str(tmp_ipynb),
            str(py_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(REPO_ROOT),
    )
    if result.returncode != 0:
        tmp_ipynb.unlink(missing_ok=True)
        raise RuntimeError(f"Jupytext sync failed for {py_path}: {result.stderr}")

    if not tmp_ipynb.exists():
        raise FileNotFoundError(f"Expected temp .ipynb not found after sync: {tmp_ipynb}")

    return tmp_ipynb


def run_notebook(
    py_path: Path,
    parameters: dict | None = None,
    timeout: int = 300,
    output_dir: Path | None = None,
    data_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
    log_path: Path | None = None,
    cwd: Path | None = None,
) -> dict:
    """通过 Papermill 注入参数并执行 notebook。

    这是 notebook 测试的核心辅助函数，依次完成：
    1. 通过 Jupytext 将 .py 同步为 .ipynb；
    2. 使用参数覆盖执行 Papermill；
    3. 如提供 log_path，则记录逐单元格进度；
    4. 返回状态与错误信息。

    参数：
        py_path: .py notebook 源文件路径。
        parameters: 注入参数字典，覆盖 parameters 单元格默认值。
        timeout: 单个单元格超时秒数。
        output_dir: ML4T_OUTPUT_DIR 目录，将写入重定向至临时位置。
        data_dir: ML4T_DATA_PATH 目录，即测试数据位置。
        extra_env: notebook 执行时附加的环境变量。
        log_path: 追加写入的进度日志路径。

    返回：
        包含 status、error、duration_s 和 n_cells 的字典；status 为 "ok" 或 "error"。
    """
    import time

    import papermill as pm

    start = time.time()
    nb_name = py_path.stem

    def _log(msg: str) -> None:
        if log_path:
            with open(log_path, "a") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
                f.flush()

    _log(f"START {nb_name} (timeout={timeout}s)")

    # 同步为临时 .ipynb，不覆盖正式文件
    tmp_ipynb: Path | None = None
    try:
        tmp_ipynb = sync_notebook(py_path)
    except (RuntimeError, FileNotFoundError) as e:
        _log(f"SYNC_FAIL {nb_name}: {e}")
        return {
            "status": "error",
            "error": f"Jupytext sync failed: {e}",
            "duration_s": time.time() - start,
            "n_cells": 0,
        }

    ipynb_path = tmp_ipynb

    # 已执行 notebook 的输出路径
    executed_path = py_path.parent / f"_executed_{py_path.stem}.ipynb"

    # 配置执行环境。Papermill execute_notebook 会继承 os.environ，
    # 因此临时设置环境变量，并在执行后恢复
    saved_env = {}
    env_vars = {
        "MPLBACKEND": "Agg",
        "PLOTLY_RENDERER": "json",
        "DISABLE_HPO": "1",
    }
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        env_vars["ML4T_OUTPUT_DIR"] = str(output_dir)
    if data_dir:
        env_vars["ML4T_DATA_PATH"] = str(data_dir)
    if extra_env:
        env_vars.update({key: str(value) for key, value in extra_env.items()})

    # PYTHONPATH 同时包含仓库根目录和 notebook 目录，分别支持 utils 与同级模块导入
    existing = os.environ.get("PYTHONPATH", "")
    nb_dir = str(py_path.parent.resolve())
    env_vars["PYTHONPATH"] = (
        f"{REPO_ROOT}:{nb_dir}:{existing}" if existing else f"{REPO_ROOT}:{nb_dir}"
    )

    # 确保优先找到 torch 自带的 CUDA 库。系统 libcudart.so.12 可能版本过旧，
    # 缺少 torch 自带版本提供的 cudaGetDriverEntryPointByVersion 等符号
    try:
        import torch

        torch_lib = str(Path(torch.__file__).parent / "lib")
        nvidia_libs = list((Path(torch.__file__).parent.parent / "nvidia").glob("*/lib"))
        cuda_paths = [torch_lib] + [str(p) for p in nvidia_libs]
        existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
        env_vars["LD_LIBRARY_PATH"] = ":".join(cuda_paths + [existing_ld])
    except ImportError:
        pass

    remove_vars = ["TEST", "QUICK_TEST"]
    if extra_env:
        for key in extra_env:
            if key in remove_vars:
                remove_vars.remove(key)

    # 应用环境变量变更
    for key, value in env_vars.items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = value
    for key in remove_vars:
        saved_env[key] = os.environ.pop(key, None)

    # 单元格级进度始终写入 /tmp/ml4t-pm-{name}.log，便于观察
    # request_save_on_cell_execute=True 会在每个单元格后更新 notebook，
    # 可通过 watch -n5 'python -c "import json; ..."' 监控
    progress_log = Path(f"/tmp/ml4t-pm-{nb_name}.log")
    n_cells = 0
    try:
        with open(progress_log, "w") as pf:
            pf.write(f"START {nb_name} timeout={timeout}s params={parameters}\n")

        pm.execute_notebook(
            str(ipynb_path),
            str(executed_path),
            parameters=parameters or {},
            cwd=str(cwd or REPO_ROOT),
            kernel_name="python3",
            execution_timeout=timeout,
            request_save_on_cell_execute=True,
            progress_bar=False,
            log_output=True,
        )
        # 统计已执行 notebook 的单元格数量
        try:
            import nbformat

            nb = nbformat.read(str(executed_path), as_version=4)
            n_cells = len([c for c in nb.cells if c.cell_type == "code"])
        except Exception:
            pass

        elapsed = time.time() - start
        msg = f"OK    {nb_name} ({elapsed:.1f}s, {n_cells} cells)"
        _log(msg)
        with open(progress_log, "a") as pf:
            pf.write(f"{msg}\n")
        return {"status": "ok", "error": None, "duration_s": elapsed, "n_cells": n_cells}
    except pm.PapermillExecutionError as e:
        elapsed = time.time() - start
        msg = f"FAIL  {nb_name} cell {e.cell_index} ({e.ename}): {e.evalue} ({elapsed:.1f}s)"
        _log(msg)
        with open(progress_log, "a") as pf:
            pf.write(f"{msg}\n")
        return {
            "status": "error",
            "error": f"Cell {e.cell_index} ({e.ename}): {e.evalue}",
            "duration_s": elapsed,
            "n_cells": e.cell_index,
        }
    except Exception as e:
        elapsed = time.time() - start
        _log(f"FAIL  {nb_name}: {e} ({elapsed:.1f}s)")
        return {"status": "error", "error": str(e), "duration_s": elapsed, "n_cells": 0}
    finally:
        # 恢复环境变量
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        # 清理临时输入 notebook
        if tmp_ipynb is not None and tmp_ipynb.exists():
            tmp_ipynb.unlink()
        # 清理已执行 notebook
        if executed_path.exists():
            executed_path.unlink()


def collect_chapter_notebooks(repo_root: Path, chapter_range: range) -> list[Path]:
    """收集章节目录中的全部教学 notebook。

    仓库采用扁平结构；notebook 直接位于章节目录，例如
    05_synthetic_data/01_timegan.py，而不在 code/ 子目录中。

    参数：
        repo_root: 仓库根目录。
        chapter_range: 需要纳入的章节编号范围。

    返回：
        排序后的 .py notebook 路径列表。
    """
    notebooks = []
    for chapter_dir in sorted(repo_root.glob("[0-9][0-9]_*")):
        if not chapter_dir.is_dir():
            continue

        # 从目录名提取章节编号
        try:
            ch_num = int(chapter_dir.name[:2])
        except ValueError:
            continue

        if ch_num not in chapter_range:
            continue

        # notebook 直接位于章节目录
        for notebook in sorted(chapter_dir.glob("*.py")):
            # 跳过非 notebook 文件；使用 startswith 避免误匹配，
            # 例如 "test_" 不应匹配 "backtest_"
            if any(
                notebook.name.startswith(prefix)
                for prefix in [
                    "test_",
                    "conftest",
                    "extract_book_figures",
                    "export_figures",
                    "batch_",
                ]
            ) or any(x in notebook.name for x in ["__pycache__", "__init__"]):
                continue

            # 跳过归档、草稿和保留目录
            if any(
                x in str(notebook)
                for x in ["_archive", "archived", "drafts", "inventory", "_reserved"]
            ):
                continue

            # 跳过以下划线开头的辅助文件
            if notebook.name.startswith("_"):
                continue

            if not notebook.name[0].isdigit() and not notebook.with_suffix(".ipynb").exists():
                continue

            notebooks.append(notebook)

    return notebooks
