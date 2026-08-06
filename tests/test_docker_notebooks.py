"""测试需要 Docker 环境（py312、neo4j、benchmark）的 notebook。

整体流程与 ``test_chapter_notebooks.py`` 相同，但忽略 ``overrides.yaml`` 中的 skip
标记。这些 notebook 在原生 uv 环境中会因缺少 signatory、gensim、esig、
tfcausalimpact 或 Neo4j 等依赖而跳过，但可在对应 Docker 镜像中运行。

skip 标记仍保留在 ``overrides.yaml``，供原生 uv runner 使用；本文件则在依赖齐备的
Docker 环境中执行它们。

用法：
    # Py312 notebook（signatory、gensim、esig、pfhedge、tfcausalimpact、torch CUDA 问题）
    python -m pytest tests/test_docker_notebooks.py -v -k "03_sigcwgan or ..."

    # Neo4j notebook
    python -m pytest tests/test_docker_notebooks.py -v -k "08_8k_event_extraction or ..."

    # Benchmark notebook
    python -m pytest tests/test_docker_notebooks.py -v -k "18_storage_benchmark_database or ..."
"""

from pathlib import Path

import pytest

from tests.pm_helpers import (
    collect_chapter_notebooks,
    current_test_tier,
    get_overrides,
    get_tier,
    run_notebook,
)

REPO_ROOT = Path(__file__).parent.parent

# 收集第 1 至 26 章全部教学 notebook 及数据层 notebook
CHAPTER_RANGE = range(1, 27)
CHAPTER_NOTEBOOKS = collect_chapter_notebooks(REPO_ROOT, CHAPTER_RANGE)
for notebook in sorted(REPO_ROOT.glob("data/**/dataset_card.py")):
    CHAPTER_NOTEBOOKS.append(notebook)


@pytest.mark.parametrize(
    "notebook_path",
    CHAPTER_NOTEBOOKS,
    ids=lambda p: p.relative_to(REPO_ROOT).as_posix().replace("/", "::"),
)
def test_docker_notebook(notebook_path, populated_data_dir, seeded_output_dir):
    """通过 Papermill 执行 notebook，并忽略 skip 标记。

    该流程与 ``test_chapter_notebook()`` 相同，但不遵守 ``overrides.yaml`` 中的
    ``skip`` 键，使 Docker CI 能运行因原生 uv 环境缺少模块而跳过的 notebook。

    GPU skip 仍然生效，因为 Docker CI runner 不提供 GPU。
    """
    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    # tier 路由仍生效。Docker 测试通常属于 per_commit，但这里沿用原生 uv runner
    # 基于环境变量的同一套门控规则。
    nb_tier = get_tier(overrides)
    run_tier = current_test_tier()
    if nb_tier != run_tier:
        pytest.skip(f"Tier {nb_tier} — current run tier is {run_tier}")

    # 注意：此处有意不检查 overrides.get("skip")，因为 Docker 已提供缺失依赖。

    # GPU 要求仍然生效，因为 CI runner 没有 GPU
    if overrides.get("gpu"):
        try:
            import torch

            if not torch.cuda.is_available():
                pytest.skip("GPU required but not available")
        except ImportError:
            pytest.skip("GPU required but torch not installed")

    timeout = overrides.get("timeout", 300)
    parameters = overrides.get("parameters", {})

    result = run_notebook(
        py_path=notebook_path,
        parameters=parameters,
        timeout=timeout,
        output_dir=seeded_output_dir,
        data_dir=populated_data_dir,
    )

    if result["status"] == "error":
        pytest.fail(
            f"\n{'=' * 70}\n"
            f"Notebook failed: {rel_path}\n"
            f"{'=' * 70}\n"
            f"Error: {result['error']}\n"
            f"{'=' * 70}\n"
        )
