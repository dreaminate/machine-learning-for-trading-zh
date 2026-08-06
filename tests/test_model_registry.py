"""隔离验证模型 notebook 是否生成正确的 registry 记录。

在隔离环境中以最小参数运行每个案例研究的模型 notebook（stage >= 06）。生产数据通过
符号链接只读访问；registry.db、预测和结果 JSON 等全部写入临时目录。

测试绝不会打开或修改生产 registry。

执行方式：
    1. session fixture 创建临时目录，并链接只读数据；
    2. 通过 Papermill 以大幅缩减的参数执行每个 notebook；
    3. ML4T_OUTPUT_DIR 将 get_case_study_dir() 的全部写入重定向至临时目录；
    4. 每次运行后查询测试 registry.db，核对预期记录。

目标是覆盖代码路径，而非评价模型质量。参数降至仍能完整执行“训练→注册→预测”循环的
最低水平：
MAX_SYMBOLS=3, MAX_FOLDS=2, N_EPOCHS=2, NUM_BOOST_ROUND=20.

用法：
    # 全部模型 notebook，约 15-20 分钟
    uv run pytest tests/test_model_registry.py -v

    # 指定案例研究
    uv run pytest tests/test_model_registry.py -v -k "crypto_perps_funding"

    # 全部案例研究中的指定模型族
    uv run pytest tests/test_model_registry.py -v -k "06_linear"

    # 单个 notebook
    uv run pytest tests/test_model_registry.py -v -k "etfs and 06_linear"

    # 仅收集，查看将运行哪些测试
    uv run pytest tests/test_model_registry.py --collect-only
"""

import re
import sqlite3
from pathlib import Path

import pytest

from tests.pm_helpers import get_overrides, run_notebook

REPO_ROOT = Path(__file__).parent.parent
PROD_CS_DIR = REPO_ROOT / "case_studies"

# 按规模从小到大排序，以更快获得反馈
CASE_STUDIES = [
    "crypto_perps_funding",
    "fx_pairs",
    "cme_futures",
    "etfs",
    "sp500_options",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "us_equities_panel",
]

# 包含生产流程文件的只读目录
# 通过符号链接放入测试输出目录，供模型 notebook 读取
# run_log/、results/、models/ 等写入目录均由测试重新创建
_READ_ONLY_DIRS = {"config", "features", "labels"}

# 模型 notebook 的最小阶段编号
_MODEL_STAGE_MIN = 6

# 不属于模型 notebook 的后缀，包括回测、策略和诊断
# 这些 notebook 依赖上游预测，应单独测试
_EXCLUDED_SUFFIXES = frozenset(
    {
        "backtest",
        "backtest_sweep",
        "backtest_analysis",
        "portfolio_management",
        "costs",
        "risk_management",
        "model_analysis",
        "strategy_analysis",
        "synthesis",
        "ic_diagnostic",
        "prediction_ingestion",
    }
)

# 潜在因子模型需要比其他模型族更多的标的，因为因子提取要求横截面足够宽，
# 才能估计协方差矩阵
_LATENT_FACTOR_SUFFIXES = frozenset(
    {
        "latent_factors",
        "pca",
        "ipca",
        "sdf",
        "cae",
        "sae",
        "term_structure_pca",
    }
)
_LATENT_FACTOR_OVERRIDES = {
    "MAX_SYMBOLS": 10,
    "N_FACTORS": 3,
}

# 月频等稀疏数据案例需要更多标的，确保 CV 划分有足够观测
_SPARSE_DATA_CASE_STUDIES = frozenset({"us_firm_characteristics"})
_SPARSE_DATA_OVERRIDES = {"MAX_SYMBOLS": 20}

# 覆盖代码路径所需的最小参数。最后应用，以覆盖 overrides.yaml 中的设置；
# 目标是以最低负载完整执行“训练→注册→预测”循环
_QUICK_PARAMS = {
    "MAX_SYMBOLS": 3,
    "MAX_FOLDS": 2,
    "N_EPOCHS": 2,
    "NUM_BOOST_ROUND": 20,
    "BATCH_SIZE": 64,
    "LOOKBACK": 24,  # PatchTST 要求 lookback + stride >= patch_len；24 留有余量
    "MAX_SAMPLES": 1000,
    "CV_FOLDS": 2,
    "N_PLACEBO": 3,
    "N_FACTORS": 2,
    "FORCE_RETRAIN": True,
}

# 已知使用 register=True 的模型后缀，会写入 training_runs 与 prediction_sets
# 按 NN_ 前缀后的后缀匹配，因为 notebook 编号在不同案例中并不一致，
# 例如 causal_dml 可能编号为 10、11、12 或 13
# 来源：grep -l "register=True" case_studies/*/[0-9][0-9]_*.py
_REGISTERING_SUFFIXES = frozenset(
    {
        "linear",
        "gbm",
        "tabular_dl",
        "dl_lstm",
        "dl_patchtst",
        "dl_tsmixer",
        "dl_nlinear",
        "dl_tcn",
        # 注意：causal_dml notebook 将 DML 效应估计注册到 causal_runs，而非 training_runs，
        # 因此刻意不放入该集合。NN_latent_factors 只是索引 notebook，仅展示已注册模型中
        # 最佳的因子 IC；具体因子模型以各自子名称 pca/ipca/sdf/cae/sae 注册。
        # 两类 notebook 仍会执行，只跳过 training_runs 注册断言
        "ipca",
        "pca",
        "sdf",
        "cae",
        "sae",
    }
)

# 深度学习 notebook 使用 entry_point = "dl_{model}"，例如 "dl_lstm"，
# 而非完整文件 stem "09_dl_lstm"。这里将 stage stem 映射到实际 entry_point
_DL_RE = re.compile(r"^\d{2}_(dl_.+)$")


def _expected_entry_point(stage: str) -> str:
    """返回 notebook 在 registry 中使用的 entry_point。"""
    m = _DL_RE.match(stage)
    if m:
        return m.group(1)  # "09_dl_lstm" 转为 "dl_lstm"
    return stage  # "06_linear" 保持不变


_STAGE_RE = re.compile(r"^(\d{2})_")


# ---------------------------------------------------------------------------
# 收集测试
# ---------------------------------------------------------------------------


def _collect_model_notebooks() -> list[tuple[str, str, Path]]:
    """发现全部案例研究中 stage >= 06 的模型 notebook。

    返回 `(case_study, stage_stem, notebook_path)` 元组，先按案例研究顺序排序，
    再按案例内文件名排序。
    """
    tests = []
    for cs in CASE_STUDIES:
        cs_dir = PROD_CS_DIR / cs
        if not cs_dir.exists():
            continue
        for notebook in sorted(cs_dir.glob("[0-9][0-9]_*.py")):
            if notebook.name.startswith("_"):
                continue
            match = _STAGE_RE.match(notebook.name)
            if not match:
                continue
            stage_num = int(match.group(1))
            if stage_num < _MODEL_STAGE_MIN:
                continue
            # 跳过回测、策略和诊断等非模型 notebook
            suffix = notebook.stem[len(match.group(0)) :]
            if suffix in _EXCLUDED_SUFFIXES:
                continue
            tests.append((cs, notebook.stem, notebook))
    return tests


MODEL_TESTS = _collect_model_notebooks()


# ---------------------------------------------------------------------------
# 测试夹具
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def isolated_model_output(tmp_path_factory):
    """创建隔离输出目录，并链接生产数据。

    对每个案例研究，从生产目录链接只读的 config/、features/、labels/，使模型 notebook
    能加载上游文件。run_log/、results/、models/ 等写入目标不建立链接，由 notebook
    在临时目录中重新创建。

    返回临时根目录；该路径作为 output_dir 传给 run_notebook，并设置 ML4T_OUTPUT_DIR。
    """
    import shutil

    test_root = tmp_path_factory.mktemp("model_registry_test")

    for cs in CASE_STUDIES:
        prod_cs = PROD_CS_DIR / cs
        if not prod_cs.exists():
            continue

        test_cs = test_root / cs
        test_cs.mkdir()

        for subdir in _READ_ONLY_DIRS:
            src = prod_cs / subdir
            if src.exists():
                (test_cs / subdir).symlink_to(src.resolve())

    # 写入全局 preset 库 case_studies/config/{model_type}/*.yaml
    # 设置 ML4T_OUTPUT_DIR 后，load_configs() 将 {case_dir.parent}/config/
    # 解析为 test_root/config/。若缺失，加载 GBM、DL、TabDL、latent、causal
    # preset 的 notebook 都会失败
    global_config_src = PROD_CS_DIR / "config"
    global_config_dst = test_root / "config"
    if global_config_src.exists():
        shutil.copytree(global_config_src, global_config_dst)
        # 将 preset 调整为最小运行负载，例如 2 个 epoch
        from tests.conftest import _patch_presets_for_testing

        _patch_presets_for_testing(global_config_dst)

    return test_root


LOG_PATH = Path("/tmp/model_registry_test.log")


@pytest.fixture(scope="session", autouse=True)
def _init_log():
    """初始化进度日志，并将 Papermill 单元格输出写入该日志。"""
    import logging
    import time

    with open(LOG_PATH, "w") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] === Model Registry Test Suite ===\n")
        f.write(f"[{time.strftime('%H:%M:%S')}] {len(MODEL_TESTS)} tests collected\n")
        f.flush()

    # 将 Papermill 单元格进度和 notebook print() 输出写入日志文件
    # Papermill 使用 "papermill" logger 而非 "papermill.execute" 记录单元格标记与输出；
    # 添加文件 handler，使其不受 pytest 日志级别影响
    handler = logging.FileHandler(LOG_PATH)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    for logger_name in ("papermill", "papermill.execute"):
        logger = logging.getLogger(logger_name)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # 不污染 pytest 捕获输出


# ---------------------------------------------------------------------------
# Registry 辅助函数
# ---------------------------------------------------------------------------


def _query_registry(db_path: Path, table: str, where: str = "") -> list[dict]:
    """查询 registry 表，并以字典形式返回记录。"""
    if not db_path.exists():
        return []
    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        sql = f"SELECT * FROM {table}"
        if where:
            sql += f" WHERE {where}"
        return [dict(r) for r in db.execute(sql).fetchall()]
    except sqlite3.OperationalError:
        return []
    finally:
        db.close()


def _registry_summary(db_path: Path) -> dict:
    """返回用于报告的 registry 内容摘要。"""
    return {
        "training_runs": len(_query_registry(db_path, "training_runs")),
        "prediction_sets": len(_query_registry(db_path, "prediction_sets")),
        "prediction_metrics": len(_query_registry(db_path, "prediction_metrics")),
    }


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_study,stage,notebook_path",
    MODEL_TESTS,
    ids=[f"{cs}::{stage}" for cs, stage, _ in MODEL_TESTS],
)
def test_model_notebook(case_study, stage, notebook_path, isolated_model_output):
    """隔离运行模型 notebook，并验证 registry 输出。

    步骤如下：
    1. 读取逐 notebook 覆盖项，包括 timeout、parameters、skip/gpu 标志；
    2. 与默认缩减参数合并，例如 MAX_SYMBOLS=15、MAX_FOLDS=2；
    3. 通过 Papermill 执行，并由 ML4T_OUTPUT_DIR 重定向至隔离临时目录；
    4. 断言执行成功；
    5. 对 register=True 的 notebook，断言 registry 记录存在。
    """
    # 处理跳过条件与参数覆盖
    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    if overrides.get("skip"):
        pytest.skip(overrides.get("skip_reason", "marked skip in overrides"))

    if overrides.get("gpu"):
        try:
            import torch

            if not torch.cuda.is_available():
                pytest.skip("GPU required but not available")
        except ImportError:
            pytest.skip("torch not installed")

    # 参数
    # 先读取 overrides.yaml，再覆盖全部快速测试参数
    # 快速参数优先，因为目标是最小运行负载，而不是保留 overrides.yaml 的规模
    # Papermill 对未知参数只警告不报错，因此可统一注入，即使 notebook 未全部使用
    override_params = overrides.get("parameters", {})
    parameters = {**override_params, **_QUICK_PARAMS}

    # 潜在因子模型需要更宽的横截面进行因子提取
    stage_match_p = _STAGE_RE.match(stage)
    suffix_p = stage[len(stage_match_p.group(0)) :] if stage_match_p else stage
    if suffix_p in _LATENT_FACTOR_SUFFIXES:
        parameters.update(_LATENT_FACTOR_OVERRIDES)

    # 月频等稀疏数据案例需要更多标的
    if case_study in _SPARSE_DATA_CASE_STUDIES:
        parameters.update(_SPARSE_DATA_OVERRIDES)

    default_timeout = 600 if suffix_p in _LATENT_FACTOR_SUFFIXES else 300
    timeout = overrides.get("timeout", default_timeout)

    # 运行前记录 registry 状态
    registry_db = isolated_model_output / case_study / "run_log" / "registry.db"
    before = _registry_summary(registry_db)

    # 执行 notebook
    result = run_notebook(
        py_path=notebook_path,
        parameters=parameters,
        timeout=timeout,
        output_dir=isolated_model_output,
        log_path=LOG_PATH,
    )

    assert result["status"] == "ok", (
        f"\n{'=' * 70}\nFAILED: {case_study}::{stage}\n{'=' * 70}\n{result['error']}\n{'=' * 70}"
    )

    # 对执行注册的 notebook 检查 registry
    after = _registry_summary(registry_db)

    # 按后缀判断该 notebook 是否应执行注册
    stage_match = _STAGE_RE.match(stage)
    suffix = stage[len(stage_match.group(0)) :] if stage_match else stage
    expects_registration = suffix in _REGISTERING_SUFFIXES

    if expects_registration:
        new_training = after["training_runs"] - before["training_runs"]
        new_predictions = after["prediction_sets"] - before["prediction_sets"]

        # 检查新增记录或 upsert 更新记录
        # 部分 notebook（如 12_pca）会重新注册早期 notebook（11_latent_factors）
        # 已创建的配置，因此新增行数可能为 0，但 entry_point 会更新
        expected_ep = _expected_entry_point(stage)
        runs = _query_registry(
            registry_db,
            "training_runs",
            f"entry_point = '{expected_ep}'",
        )

        if new_training > 0:
            assert new_predictions > 0, (
                f"{case_study}::{stage} created {new_training} training_runs "
                f"but 0 new prediction_sets"
            )
            print(
                f"\n  Registry OK: +{new_training} training_runs, "
                f"+{new_predictions} prediction_sets"
            )
        elif len(runs) > 0:
            print(
                f"\n  Registry OK: {len(runs)} training_runs with "
                f"entry_point='{expected_ep}' (upserted, no net new rows)"
            )
        else:
            # 既无新增记录，也无匹配 entry_point，属于真实失败
            msg = (
                f"{case_study}::{stage} has register=True but created "
                f"0 new training_runs and found 0 with "
                f"entry_point='{expected_ep}' (total: {after['training_runs']})"
            )
            raise AssertionError(msg)
    else:
        # 不执行注册的 notebook 只报告运行结果
        new_training = after["training_runs"] - before["training_runs"]
        if new_training > 0:
            print(
                f"\n  Note: {stage} created {new_training} training_runs "
                f"(not in _REGISTERING_NOTEBOOKS set — consider adding)"
            )
        else:
            print("\n  OK (no registry writes expected)")
