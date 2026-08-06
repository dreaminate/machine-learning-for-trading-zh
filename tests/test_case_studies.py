"""通过 Papermill 参数注入测试案例流水线 notebook。

每个案例 notebook 都基于测试数据仓库中预先生成的中间产物（标签、特征、预测和
registry）独立运行。单个 notebook 失败不会级联跳过后续 notebook。

阶段由程序自动发现：案例目录中任何 ``[0-9][0-9]_*.py`` 文件都视为一个流水线阶段。

用法：
    # 测试所有案例
    pytest tests/test_case_studies.py -v

    # 测试指定案例
    pytest tests/test_case_studies.py -v -k "etfs"

    # 测试指定阶段
    pytest tests/test_case_studies.py -v -k "03_features"
"""

import re
from pathlib import Path

import pytest

from tests.pm_helpers import current_test_tier, get_overrides, get_tier, run_notebook

REPO_ROOT = Path(__file__).parent.parent

# 全部案例
CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

# 带编号的流水线阶段模式；允许单字母后缀，例如按估计器拆分的 10a_pca、11b_ipca。
_STAGE_RE = re.compile(r"^\d{2}[a-z]?_")


def _collect_case_study_tests():
    """将全部案例流水线 notebook 收集为 ``(case_study, stage, path)`` 元组。

    自动发现各案例目录中匹配 ``^\\d{2}[a-z]?_`` 的文件并按编号排序，跳过以下划线
    开头的辅助文件。
    """
    tests = []
    for cs in CASE_STUDIES:
        cs_dir = REPO_ROOT / "case_studies" / cs
        if not cs_dir.exists():
            continue

        for notebook in sorted(cs_dir.glob("[0-9][0-9]*.py")):
            if notebook.name.startswith("_"):
                continue
            if not _STAGE_RE.match(notebook.name):
                continue
            stage = notebook.stem  # 例如 "06_linear" 或 "11a_pca"
            tests.append((cs, stage, notebook))

    return tests


CASE_STUDY_TESTS = _collect_case_study_tests()

print(f"Found {len(CASE_STUDY_TESTS)} case study pipeline notebooks to test")


@pytest.mark.parametrize(
    "case_study,stage,notebook_path",
    CASE_STUDY_TESTS,
    ids=lambda *args: None,  # 自定义 ID 见下方
)
def test_case_study_pipeline(
    case_study, stage, notebook_path, populated_data_dir, seeded_output_dir
):
    """通过 Papermill 执行一个案例流水线阶段。

    各 notebook 独立运行；标签、特征、预测和 registry 等中间产物已在测试数据
    仓库中预先生成。
    """
    # 检查案例级 skip，例如 "case_studies/nasdaq100_microstructure"
    cs_key = f"case_studies/{case_study}"
    cs_overrides = get_overrides(cs_key)
    if cs_overrides.get("skip"):
        pytest.skip(f"Skipped: {cs_overrides.get('skip_reason', 'case study skipped')}")

    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    # tier 路由：notebook tier 与当前运行 tier 不一致时跳过
    nb_tier = get_tier(overrides)
    run_tier = current_test_tier()
    if nb_tier != run_tier:
        pytest.skip(f"Tier {nb_tier} — current run tier is {run_tier}")

    # 参数覆盖要求跳过时不执行
    if overrides.get("skip"):
        reason = overrides.get("skip_reason", "marked skip in overrides")
        pytest.skip(f"Skipped: {reason}")

    # 检查必需 import，例如 gensim、signatory、duckdb
    requires = overrides.get("requires_import")
    if requires:
        pkg = requires if isinstance(requires, str) else requires[0]
        try:
            __import__(pkg)
        except ImportError:
            pytest.skip(f"Requires {pkg} (not installed in this Docker image)")

    # 检查 GPU 要求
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
            f"Pipeline failed: {case_study}::{stage}\n"
            f"{'=' * 70}\n"
            f"Error: {result['error']}\n"
            f"{'=' * 70}\n"
        )


# 自定义测试 ID
def pytest_collection_modifyitems(items):
    """为案例测试设置便于阅读的测试 ID。"""
    for item in items:
        if "test_case_study_pipeline" in item.name and hasattr(item, "callspec"):
            cs = item.callspec.params.get("case_study", "")
            stage = item.callspec.params.get("stage", "")
            item._nodeid = f"{item.parent.nodeid}::{cs}::{stage}"
