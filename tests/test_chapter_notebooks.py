"""通过 Papermill 参数注入测试各章教学 notebook。

旧版 ``TEST=1`` 环境变量会产生分叉代码路径。本模块改用 Papermill 向 notebook
注入中等规模的参数覆盖，使测试与教学始终执行同一条代码路径，只改变计算规模。

设置 ``ML4T_OUTPUT_DIR`` 且目录中已有 ``generate_intermediates.py`` 生成的中间产物时，
依赖案例产物（标签、特征、预测）的章节 notebook 会自动读取它们。CI 在测试前把
测试数据仓库中的中间产物复制到 ``ML4T_OUTPUT_DIR``，完成数据播种。

用法：
    # 测试所有章节
    pytest tests/test_chapter_notebooks.py -v

    # 测试指定章节
    pytest tests/test_chapter_notebooks.py -v -k "ch05"

    # 测试指定 notebook
    pytest tests/test_chapter_notebooks.py -v -k "tailgan"
"""

from pathlib import Path

import pytest

from tests.pm_helpers import (
    collect_chapter_notebooks,
    current_test_tier,
    get_overrides,
    get_tier,
    gpu_skip_reason,
    missing_required_env,
    run_notebook,
    sole_invocation,
)
from tests.skip_blockers import honoured_skip_reason

REPO_ROOT = Path(__file__).parent.parent

# 收集第 1 至 26 章的全部教学 notebook
CHAPTER_RANGE = range(1, 27)
CHAPTER_NOTEBOOKS = collect_chapter_notebooks(REPO_ROOT, CHAPTER_RANGE)

# 同时收集各数据集说明 notebook（data/*/dataset_card.py、data/*/*/dataset_card.py）
for notebook in sorted(REPO_ROOT.glob("data/**/dataset_card.py")):
    CHAPTER_NOTEBOOKS.append(notebook)

print(f"Found {len(CHAPTER_NOTEBOOKS)} chapter notebooks to test")


@pytest.mark.parametrize(
    "notebook_path",
    CHAPTER_NOTEBOOKS,
    ids=lambda p: p.relative_to(REPO_ROOT).as_posix().replace("/", "::"),
)
def test_chapter_notebook(notebook_path, populated_data_dir, seeded_output_dir):
    """通过 Papermill 和中等规模参数覆盖执行章节 notebook。

    每个 notebook 的运行条件如下：
    - 使用读者可见的生产默认值；
    - 注入 ``tests/overrides.yaml`` 中的中等规模参数；
    - 将 ``ML4T_OUTPUT_DIR`` 指向已播种案例配置的输出目录；
    - 设置 ``MPLBACKEND=Agg`` 与 ``PLOTLY_RENDERER=json``，以便无界面渲染。

    marker 在 ``conftest.py`` 收集阶段应用：
    - ``pytest -m gpu``：只运行需要 GPU 的 notebook；
    - ``pytest -m "not gpu"``：只运行 CPU notebook。
    """
    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    # tier 路由：notebook tier 与当前运行 tier 不一致时跳过。默认 tier 为
    # per_commit；weekly/on_demand notebook 需由专用 workflow 显式设置 ML4T_TEST_TIER。
    nb_tier = get_tier(overrides)
    run_tier = current_test_tier()
    if nb_tier != run_tier:
        pytest.skip(f"Tier {nb_tier} — current run tier is {run_tier}")

    # Skip if overrides say so (e.g., missing test data). The skip is honoured only while the
    # condition its reason rests on still holds, so a fixture that grows the file or an image
    # that gains the module retires it with no edit here; tests/test_skip_blockers.py fails the
    # build on a declaration that has expired.
    if reason := honoured_skip_reason(overrides):
        pytest.skip(f"Skipped: {reason}")

    # Credentials the notebook cannot run without (e.g. EDGAR_IDENTITY).
    if absent := missing_required_env(overrides):
        pytest.skip(f"Requires {', '.join(absent)} (unset in this environment)")

    # 检查必需 import，例如 gensim、signatory、duckdb
    requires = overrides.get("requires_import")
    if requires:
        pkg = requires if isinstance(requires, str) else requires[0]
        try:
            __import__(pkg)
        except ImportError:
            pytest.skip(f"Requires {pkg} (not installed in this Docker image)")

    # Check GPU requirement
    reason = gpu_skip_reason(overrides)
    if reason:
        pytest.skip(reason)

    timeout = overrides.get("timeout", 300)
    # A chapter notebook is one run. `sole_invocation` raises rather than silently taking
    # the first if an entry ever declares several, because running one of five and
    # reporting the notebook as exercised is the failure this grammar exists to prevent.
    parameters = sole_invocation(overrides, key=str(rel_path)).parameters

    # 数据层 notebook 需要从自身目录运行，以便读取 config.yaml
    notebook_cwd = notebook_path.parent if "data/" in str(rel_path) else None

    result = run_notebook(
        py_path=notebook_path,
        parameters=parameters,
        timeout=timeout,
        output_dir=seeded_output_dir,
        data_dir=populated_data_dir,
        cwd=notebook_cwd,
    )

    if result["status"] == "error":
        pytest.fail(
            f"\n{'=' * 70}\n"
            f"Notebook failed: {rel_path}\n"
            f"{'=' * 70}\n"
            f"Error: {result['error']}\n"
            f"{'=' * 70}\n"
        )
