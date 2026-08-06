"""ML4T 测试套件的 Pytest fixture。

支持两种运行模式：
1. CI（GHA）：ML4T_DATA_PATH 指向私有仓库中预先下采样的真实数据，
   populated_data_dir 直接返回该路径，无需生成合成数据；
2. 本地开发：ML4T_DATA_PATH 指向完整生产数据或测试数据。
"""

import json
import os
import shutil
import time
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent

# 需要把 config/setup.yaml 写入测试输出目录的案例研究 ID
CASE_STUDY_IDS = [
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


@pytest.fixture(scope="session", autouse=True)
def ci_env_setup():
    """在 CI 中创建 .env；此时 ML4T_DATA_PATH 由外部设置。

    utils/config.py 要求 .env 文件存在。CI 的环境变量由 workflow 设置，但仍需创建
    .env，避免导入时触发 FileNotFoundError。
    """
    env_file = REPO_ROOT / ".env"
    created = False

    if not env_file.exists():
        # 为 CI 创建最小 .env
        env_file.write_text(
            f"ML4T_PATH={REPO_ROOT}\n"
            f"ML4T_DATA_PATH={os.environ.get('ML4T_DATA_PATH', REPO_ROOT / 'data')}\n"
        )
        created = True

    yield

        # 清理 CI 创建的 .env，不留下测试文件
    if created and env_file.exists():
        env_file.unlink()


def _resolve_data_path() -> Path | None:
    """从环境变量、.env 或默认位置解析 ML4T_DATA_PATH。

    pytest-xdist worker 可能不会继承父进程设置的环境变量，因此还需检查 .env 和已知的
    测试数据目录。
    """
    # 1. 显式环境变量，适用于单进程 pytest 与 CI
    env_path = os.environ.get("ML4T_DATA_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.exists() and any(p.iterdir()):
            return p

    # 2. 从 .env 读取，适用于 xdist worker
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("ML4T_DATA_PATH") and "=" in line:
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val and not val.startswith("#"):
                    p = Path(val).expanduser().resolve()
                    if p.exists() and any(p.iterdir()):
                        return p

    # 3. 已知的测试数据仓库位置
    test_data = Path.home() / "ml4t" / "test-data" / "data"
    if test_data.exists() and (test_data / "etfs").exists():
        return test_data

    # 4. 默认使用仓库自身的 data/ 目录
    repo_data = REPO_ROOT / "data"
    if repo_data.exists() and any(repo_data.glob("*/*.parquet")):
        return repo_data

    return None


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory):
    """返回测试使用的数据目录。

    依次从环境变量、.env、已知测试数据仓库位置或仓库 data/ 目录解析
    ML4T_DATA_PATH，并兼容 pytest-xdist。
    """
    resolved = _resolve_data_path()
    if resolved:
        os.environ["ML4T_DATA_PATH"] = str(resolved)
        return resolved

    # 回退：创建临时目录
    data_dir = tmp_path_factory.mktemp("ml4t_data")
    os.environ["ML4T_DATA_PATH"] = str(data_dir)
    return data_dir


@pytest.fixture(scope="session")
def populated_data_dir(test_data_dir):
    """返回已准备测试数据的数据目录。

    若 ML4T_DATA_PATH 指向预先准备的数据，例如 GHA 检出的
    ml4t/third-edition-test-data，则直接返回该路径。
    """
    if (test_data_dir / "etfs" / "market" / "etf_universe.parquet").exists():
        return test_data_dir

    pytest.skip("No test data available. Set ML4T_DATA_PATH or run in CI.")


@pytest.fixture(scope="session")
def intermediates_dir(test_data_dir):
    """返回包含预计算流程中间结果的目录。

    第 11 章及后续章节需要上游阶段生成的 label 与 feature；这些文件已预计算并存放在
    测试数据仓库中。
    """
    idir = test_data_dir.parent / "intermediates"
    if idir.exists() and any(idir.iterdir()):
        return idir
    return None


@pytest.fixture(scope="session")
def seeded_output_dir(tmp_path_factory):
    """返回已写入案例配置文件的 session 级输出目录。

    章节 notebook 通过 get_case_study_dir() 读取案例 setup.yaml。即使
    ML4T_OUTPUT_DIR 将写入重定向至临时目录，这些配置也必须存在。本 fixture 将正式配置
    复制到测试输出目录，供 notebook 查找。

    使用 pytest-xdist 时，每个 worker 使用独立子目录，避免多个 worker 同时执行
    shutil.rmtree/copytree 产生竞争。
    """
    base_dir = os.environ.get("ML4T_OUTPUT_DIR")
    if base_dir:
        # 使用 xdist 时追加 worker id，避免竞争
        worker_id = os.environ.get("PYTEST_XDIST_WORKER", "")
        if worker_id:
            output_dir = Path(base_dir) / f"worker_{worker_id}"
        else:
            output_dir = Path(base_dir)
    else:
        output_dir = tmp_path_factory.mktemp("ml4t_output")

    # 设置环境变量，使 notebook 使用当前 worker 的输出目录
    os.environ["ML4T_OUTPUT_DIR"] = str(output_dir)

    cs_root = REPO_ROOT / "case_studies"

    # 复制逐案例配置，包括 setup.yaml、训练菜单和回测 preset
    for cs_id in CASE_STUDY_IDS:
        src_config_dir = cs_root / cs_id / "config"
        if not src_config_dir.exists():
            continue
        dst_config_dir = output_dir / cs_id / "config"
        if dst_config_dir.exists():
            shutil.rmtree(dst_config_dir)
        shutil.copytree(src_config_dir, dst_config_dir)
        _trim_label_configs(dst_config_dir)

    # 复制全局模型 preset（case_studies/config/），使 load_configs() 能找到它们
    # load_configs() 从 {case_dir.parent}/config/{model_type}/*.yaml 解析 preset
    # 使用复制而非符号链接，以便为快速测试修改 preset
    global_config_src = cs_root / "config"
    global_config_dst = output_dir / "config"
    if global_config_src.exists():
        if global_config_dst.exists():
            shutil.rmtree(global_config_dst)
        shutil.copytree(global_config_src, global_config_dst)
        _patch_presets_for_testing(global_config_dst)

    # 从测试数据仓库复制流程中间结果，包括 features、labels、run_log
    # 这些文件已预计算，使第 11 章及后续 notebook 无需先执行完整流程
    # 先检查与 data 同级的位置，再检查已知路径
    data_path = _resolve_data_path()
    intermediates_root = None
    if data_path:
        candidate = Path(data_path).parent / "intermediates"
        if candidate.exists():
            intermediates_root = candidate
    if intermediates_root is None:
        # 已知的测试数据仓库位置
        candidate = Path.home() / "ml4t" / "test-data" / "intermediates"
        if candidate.exists():
            intermediates_root = candidate
    if intermediates_root and intermediates_root.exists():
        for cs_id in CASE_STUDY_IDS:
            src = intermediates_root / cs_id
            if not src.exists():
                continue
            dst = output_dir / cs_id
            # 复制 features、labels、evaluation、run_log、results、benchmark，
            # 即下游 notebook 会在 get_case_study_dir() 中查找的内容
            for subdir in ["features", "labels", "evaluation", "run_log", "results", "benchmark"]:
                src_sub = src / subdir
                dst_sub = dst / subdir
                if src_sub.exists() and not dst_sub.exists():
                    shutil.copytree(src_sub, dst_sub)
            # 复制直接位于 intermediates/{cs_id}/ 的顶层中间文件，例如
            # etfs/eligibility.csv、protocol.yaml、baseline_checkpoint.yaml
            # 下游 notebook（etfs 02_labels、03_financial_features）通过
            # get_case_study_dir() 读取，缺失时会触发 FileNotFoundError
            for item in src.iterdir():
                if item.is_file():
                    dst_file = dst / item.name
                    if not dst_file.exists():
                        dst.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, dst_file)
            # 对齐 schema：测试数据预测 parquet 使用旧字段 y_score / y_true / fold_id，
            # 生产 registry 使用 prediction / actual / fold。就地重命名，使通过
            # get_case_study_dir() 读取的 notebook 直接看到标准字段，无需逐 notebook 兼容层
            preds_root = dst / "run_log" / "predictions"
            if preds_root.exists():
                _migrate_predictions_schema(preds_root)

    # 复制非案例研究的章节级中间结果
    # 这些文件供下游教学 notebook 使用，但不属于逐案例流程，例如第 16 章信号比较、
    # 第 20 章综合分析
    if intermediates_root and intermediates_root.exists():
        for extra_id in ["ch16_signal_method_comparison", "ch20_synthesis"]:
            src = intermediates_root / extra_id
            if not src.exists():
                continue
            dst = output_dir / extra_id
            if not dst.exists():
                shutil.copytree(src, dst)

    # 写入最小结果 fixture，使潜在因子、深度学习与回测等下游 notebook 无需依赖上游执行
    # 即可找到基线结果。用于补足中间数据未覆盖的文件，例如第 25 章演示预测、
    # 第 15 章因果 JSON 与合成 registry 记录
    from tests.fixtures.seed_results import seed_results

    seed_results(output_dir, CASE_STUDY_IDS)

    # 为 AQR 因子数据创建符号链接，使 AQRFactorProvider 可在 ~/ml4t/data/aqr_factors 找到
    aqr_src = data_path.parent / "data" / "factors" / "aqr" if data_path else None
    if aqr_src is None:
        aqr_src = Path.home() / "ml4t" / "test-data" / "data" / "factors" / "aqr"
    aqr_dst = Path.home() / "ml4t" / "data" / "aqr_factors"
    if aqr_src.exists() and not aqr_dst.exists():
        aqr_dst.parent.mkdir(parents=True, exist_ok=True)
        aqr_dst.symlink_to(aqr_src)

    return output_dir


# ---------------------------------------------------------------------------
# 修改 preset，降低 CI 与测试运行负载
# ---------------------------------------------------------------------------

# 对复制的 preset YAML 按模型类型应用覆盖
# 目标是在完整覆盖训练循环与 registry 的前提下，将负载降至最低
_TEST_PRESET_PATCHES: dict[str, dict] = {
    "lgb": {"max_iterations": 2, "checkpoint_interval": 1},
    # 深度学习模型族：2 个 epoch，每个 epoch 保存 checkpoint
    "lstm": {"n_epochs": 2, "checkpoint_interval": 1},
    "tsmixer": {"n_epochs": 2, "checkpoint_interval": 1},
    "tcn": {"n_epochs": 2, "checkpoint_interval": 1},
    "nlinear": {"n_epochs": 2, "checkpoint_interval": 1},
    "patchtst": {"n_epochs": 2, "checkpoint_interval": 1},
    # TabDL：2 个 epoch
    "tabm": {"n_epochs": 2, "checkpoint_interval": 1},
    # 潜在因子：2 个 epoch
    "cae": {"n_epochs": 2, "checkpoint_interval": 1},
    "sdf": {"n_epochs": 2, "checkpoint_interval": 1},
    "sae": {"n_epochs": 2, "checkpoint_interval": 1},
    "ipca": {"n_epochs": 2, "checkpoint_interval": 1},
}


_PREDICTION_COL_RENAMES = {
    "y_score": "prediction",
    "y_true": "actual",
    "fold_id": "fold",
}


def _migrate_predictions_schema(preds_root: Path) -> None:
    """将测试预测数据字段重命名为生产标准 schema。

    测试 parquet 使用旧约定 y_score / y_true / fold_id，生产 registry 使用
    prediction / actual / fold。对已写入的预测目录遍历一次，可避免逐 notebook 兼容层，
    同时不要求测试数据仓库立即更新。
    """
    import polars as pl

    for parquet in preds_root.rglob("predictions.parquet"):
        cols = pl.read_parquet(parquet, n_rows=0).columns
        renames = {old: new for old, new in _PREDICTION_COL_RENAMES.items() if old in cols}
        if not renames:
            continue
        df = pl.read_parquet(parquet).rename(renames)
        df.write_parquet(parquet)


def _patch_presets_for_testing(config_dir: Path) -> None:
    """将复制的 preset YAML 调整为低负载测试参数。"""
    for model_type, overrides in _TEST_PRESET_PATCHES.items():
        model_dir = config_dir / model_type
        if not model_dir.exists():
            continue
        for preset_path in model_dir.glob("*.yaml"):
            preset = yaml.safe_load(preset_path.read_text())
            if preset is None:
                continue
            preset.update(overrides)
            with open(preset_path, "w") as f:
                yaml.dump(preset, f, default_flow_style=False)


# label 配置文件中每个模型族的最大配置数，在保持覆盖面的同时控制测试耗时
# 仅适用于 sweep 配置同质的 linear 与 gbm 模型族
# DL、TabDL、latent、causal 不裁剪，因为每个配置通常对应独立 notebook，
# 例如 09_dl_lstm、10_dl_tsmixer
_MAX_CONFIGS_PER_FAMILY = 2
_TRIM_FAMILIES = {"linear", "gbm"}


def _trim_label_configs(cs_config_dir: Path) -> None:
    """将 sweep 模型族的训练菜单 YAML 裁剪至每族最多 _MAX_CONFIGS_PER_FAMILY 项。"""
    training_dir = cs_config_dir / "training"
    label_root = training_dir if training_dir.exists() else cs_config_dir
    for label_yaml in label_root.glob("fwd_*.yaml"):
        data = yaml.safe_load(label_yaml.read_text())
        if data is None or not isinstance(data, dict):
            continue
        trimmed = False
        for family, configs in data.items():
            if (
                family in _TRIM_FAMILIES
                and isinstance(configs, list)
                and len(configs) > _MAX_CONFIGS_PER_FAMILY
            ):
                data[family] = configs[:_MAX_CONFIGS_PER_FAMILY]
                trimmed = True
        if trimmed:
            with open(label_yaml, "w") as f:
                yaml.dump(data, f, default_flow_style=False)


# ---------------------------------------------------------------------------
# GPU marker：根据覆盖配置在 collection 阶段应用 @pytest.mark.gpu
# 用法：pytest -m gpu 仅运行 GPU；pytest -m "not gpu" 仅运行 CPU
# ---------------------------------------------------------------------------


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: notebook requires GPU (from overrides.yaml gpu: true)")
    config.addinivalue_line(
        "markers",
        "long_running: notebook takes >10min even with reduced params (from overrides.yaml long_running: true)",
    )
    config.addinivalue_line(
        "markers",
        "weekly: notebook tier=weekly — runs only in scheduled weekly-external workflow. "
        "To execute locally, set ML4T_TEST_TIER=weekly alongside `pytest -m weekly`; "
        "without the env var, matching items are collected but skipped.",
    )
    config.addinivalue_line(
        "markers",
        "on_demand: notebook tier=on_demand — runs only on manual dispatch (e.g., GPU Tier 3). "
        "To execute locally, set ML4T_TEST_TIER=on_demand alongside `pytest -m on_demand`; "
        "without the env var, matching items are collected but skipped.",
    )
    config.addinivalue_line(
        "markers",
        "drift: live external drift smoke (Phase 3) — one tiny real pull per free "
        "data source. Network-bound; runs only in the scheduled weekly-external "
        "workflow's `drift` job, never per-PR.",
    )


def pytest_collection_modifyitems(items):
    """根据 overrides.yaml 标志为测试项添加 marker。"""
    from tests.pm_helpers import (
        TIER_ON_DEMAND,
        TIER_WEEKLY,
        get_overrides,
        get_reruns,
        get_tier,
    )

    # pytest-rerunfailures 提供 @pytest.mark.flaky(reruns=N)。集中检测一次，
    # 使步骤 2 接入依赖后逐 notebook 重试自动生效
    try:
        import pytest_rerunfailures  # noqa: F401

        has_rerunfailures = True
    except ImportError:
        has_rerunfailures = False

    for item in items:
        if hasattr(item, "callspec") and "notebook_path" in item.callspec.params:
            nb_path = item.callspec.params["notebook_path"]
            rel = (
                nb_path.relative_to(REPO_ROOT).with_suffix("")
                if hasattr(nb_path, "relative_to")
                else nb_path
            )
            overrides = get_overrides(str(rel)) or {}
            if overrides.get("gpu"):
                item.add_marker(pytest.mark.gpu)
            if overrides.get("long_running"):
                item.add_marker(pytest.mark.long_running)

            tier = get_tier(overrides)
            if tier == TIER_WEEKLY:
                item.add_marker(pytest.mark.weekly)
            elif tier == TIER_ON_DEMAND:
                item.add_marker(pytest.mark.on_demand)

            reruns = get_reruns(overrides)
            if reruns > 0 and has_rerunfailures:
                item.add_marker(pytest.mark.flaky(reruns=reruns, reruns_delay=30))


# ---------------------------------------------------------------------------
# 增量保存结果：每项测试后写入 JSONL，即使进程被终止也能保留已完成结果
# 结果文件：/tmp/ml4t-test-results.jsonl
# ---------------------------------------------------------------------------

_RESULTS_PATH = Path(os.environ.get("ML4T_RESULTS_FILE", "/tmp/ml4t-test-results.jsonl"))
_test_start_times: dict[str, float] = {}


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """记录测试开始时间。"""
    _test_start_times[item.nodeid] = time.time()


@pytest.hookimpl(trylast=True)
def pytest_runtest_logreport(report):
    """每项测试完成后将结果写入 JSONL。"""
    if report.when != "call" and not (report.when == "setup" and report.skipped):
        return

    start = _test_start_times.pop(report.nodeid, 0)
    duration = report.duration if hasattr(report, "duration") else 0

    outcome = report.outcome  # 取值为 "passed"、"failed" 或 "skipped"

    record = {
        "nodeid": report.nodeid,
        "outcome": outcome,
        "duration_s": round(duration, 2),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if outcome == "failed" and report.longreprtext:
        record["error"] = report.longreprtext[:500]

    with open(_RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


@pytest.fixture
def clean_env():
    """提供干净环境，并在测试后恢复。"""
    saved_env = os.environ.copy()
    yield os.environ
    os.environ.clear()
    os.environ.update(saved_env)
