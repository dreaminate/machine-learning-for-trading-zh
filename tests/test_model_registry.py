"""验证模型笔记本在隔离环境中生成正确的注册表条目。

对每个案例研究中阶段编号 >= 06 的模型笔记本运行测试，使用最小参数并隔离运行环境。
通过符号链接读取生产数据；所有写入（registry.db、predictions、结果 JSON）都进入临时目录。

绝不会打开或触碰生产注册表。

设计：
    1. 会话级 fixture 创建临时目录，并通过符号链接提供只读数据
    2. 每个笔记本都通过 Papermill 运行，并大幅缩减参数
    3. ML4T_OUTPUT_DIR 将所有 get_case_study_dir() 写入重定向到临时目录
    4. 每次运行后查询测试注册表 registry.db，核对预期条目

目标是覆盖代码路径，而非评估模型质量。参数取能够执行 training→register→predict
循环并生成有效横截面指标的最小值：MAX_SYMBOLS=5、MAX_FOLDS=2、N_EPOCHS=2、
NUM_BOOST_ROUND=20。

用法：
    # All model notebooks (~15-20 min)
    uv run pytest tests/test_model_registry.py -v

    # Specific case study
    uv run pytest tests/test_model_registry.py -v -k "crypto_perps_funding"

    # Specific model family across all case studies
    uv run pytest tests/test_model_registry.py -v -k "06_linear"

    # Single notebook
    uv run pytest tests/test_model_registry.py -v -k "etfs and 06_linear"

    # Dry run — see what would be tested
    uv run pytest tests/test_model_registry.py --collect-only
"""

import sqlite3
from pathlib import Path

import pytest

from tests.pm_helpers import (
    STAGE_RE,
    get_overrides,
    gpu_skip_reason,
    resolved_registry_path,
    run_notebook,
    stage_sort_key,
)

REPO_ROOT = Path(__file__).parent.parent
PROD_CS_DIR = REPO_ROOT / "case_studies"

# 按规模从小到大排序，以便更快获得反馈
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

# 存放生产流水线制品的目录（只读）。
# 通过符号链接放入测试输出目录，供模型笔记本读取。
# 其他目录（run_log/、results/、models/）都会新建，以供写入。
_READ_ONLY_DIRS = {"config", "features", "labels"}

# 模型笔记本的最小阶段编号
_MODEL_STAGE_MIN = 6
_MODEL_STAGE_MIN_BY_CASE = {"us_firm_characteristics": 5}

# 这些后缀对应的不是模型笔记本（回测、策略、诊断）。
# 它们依赖上游预测，应单独测试。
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

# 潜在因子模型比其他模型族需要更多实体，因为提取因子所需的横截面必须足以构造协方差矩阵。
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

# 数据稀疏（按月频率）的案例研究需要更多实体，
# 才能为交叉验证切分提供足够观测值。
_SPARSE_DATA_CASE_STUDIES = frozenset({"us_firm_characteristics"})
_SPARSE_DATA_OVERRIDES = {"MAX_SYMBOLS": 20}

# 用于覆盖代码路径的最小参数。不同模型族和稀疏数据使用的默认值会在此基础上调整；
# 笔记本专属覆盖项具有最高优先级。
_QUICK_PARAMS = {
    "MAX_SYMBOLS": 5,
    "MAX_FOLDS": 2,
    "N_EPOCHS": 2,
    "NUM_BOOST_ROUND": 20,
    "BATCH_SIZE": 64,
    "LOOKBACK": 24,  # PatchTST 需要 lookback + stride >= patch_len (≥8)；24 留有余量
    "MAX_SAMPLES": 1000,
    "CV_FOLDS": 2,
    "N_PLACEBO": 3,
    "N_FACTORS": 2,
    "FORCE_RETRAIN": True,
}

# 已知会使用 register=True 的模型后缀（training_runs + prediction_sets）。
# 与 NN_ 前缀之后的后缀进行匹配，因为笔记本编号会随案例研究而变化
# （例如 causal_dml 在不同案例研究中的编号可能是 10、11、12 或 13）。
# 生成命令：grep -l "register=True" case_studies/*/[0-9][0-9]_*.py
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
        "dl_weekly",
        # 注意：causal_dml 笔记本登记到 ``causal_runs``（DML 效应估计），而非
        # ``training_runs``，因此有意不列入此集合。类似地，``NN_latent_factors`` 是一个精简索引笔记本，
        # 只展示已登记因子 IC 中最好的结果；因子模型本身会用各自的子后缀（pca/ipca/sdf/cae/sae，
        # 见下方）进行登记。两类笔记本仍会运行，只跳过它们的训练运行登记断言。
        "ipca",
        "pca",
        "sdf",
        "cae",
        "sae",
        "lstm",
        "patchtst",
        "conditional_autoencoder",
        "stochastic_discount_factor",
        "supervised_autoencoder",
    }
)


# 每个案例研究中的注册笔记本都会记录自身的文件主干名。这里以前有一份包含四个例外项的映射，
# 对应的笔记本记录的是 MODEL 名称——即迁移前 `run_case_study_model(..., notebook=f"dl_{MODEL}")`
# 写入的值。四个笔记本现已迁移到 research 边界，并改为记录文件主干名；因此映射中的预期值
# 已不再存在于任何注册表中，这条断言会在运行完全成功时失败。2026-09-02 对 canonical 注册表测量如下：
#
#   cme_futures  09_dl_lstm     2026-08-30   （原本预期写入 `dl_lstm`）
#   etfs         10_dl_tsmixer  2026-08-28   （2026-08-24 写入 `dl_tsmixer`，之后改为文件主干名）
#   sp500_options 09a_lstm      2026-09-01   （原本预期写入 `dl_lstm`）
#   sp500_options 09b_patchtst  2026-09-01   （原本预期写入 `dl_patchtst`）
#
# 文件主干名才能回答该列要回答的问题——哪本笔记本生成了此行。模型名称无法回答：不同案例研究中的
# 两本笔记本可能拟合相同模型。不要重新引入该映射；若笔记本不再记录自身文件主干名，那才是缺陷。


def _quick_parameters(
    case_study: str,
    stage: str,
    override_params: dict,
) -> tuple[dict, str]:
    parameters = dict(_QUICK_PARAMS)

    stage_match = STAGE_RE.match(stage)
    suffix = stage[len(stage_match.group(0)) :] if stage_match else stage
    if suffix in _LATENT_FACTOR_SUFFIXES:
        parameters.update(_LATENT_FACTOR_OVERRIDES)
    if case_study in _SPARSE_DATA_CASE_STUDIES:
        parameters.update(_SPARSE_DATA_OVERRIDES)
    # FORCE_RETRAIN 是训练模型族的开关，没有对应的因果模型开关。因果运行由请求本身标识，因此
    # `fx_pairs/11_causal_dml` 和 `sp500_equity_option_analytics/12_causal_dml` 一旦收到 True，就会抛出
    # "an identical complete causal request is reused; change the request to refit"；九个因果笔记本中
    # 只有这两个声明了该参数。只要能访问案例研究的 01-05 阶段制品，注入此参数就会使两者都失败；
    # 使用 --case-study 创建的维护者工作树都能访问这些制品。新建工作树会更早跳过此测试，因此看不到此问题。
    # 在处理 override_params 之前移除此参数，这样需要它的笔记本仍可在 overrides.yaml 中重新声明。
    if suffix == "causal_dml":
        parameters.pop("FORCE_RETRAIN", None)
    parameters.update(override_params)
    return parameters, suffix


def test_a_causal_notebook_is_not_asked_to_force_a_retrain() -> None:
    """训练模型族有此开关，但因果模型没有对应项。

    两本声明了 FORCE_RETRAIN 的因果笔记本都会因收到此参数而报错，不会按它的值执行，因此注入默认值
    会让它们在第 6 个单元格、尚未拟合时就中止。笔记本仍可通过自己的覆盖项重新启用该参数；因此此处
    检查的是默认值，而不是确认参数不存在。
    """
    causal, suffix = _quick_parameters("fx_pairs", "11_causal_dml", {})
    assert suffix == "causal_dml"
    assert "FORCE_RETRAIN" not in causal

    training, _ = _quick_parameters("fx_pairs", "06_linear", {})
    assert training["FORCE_RETRAIN"] is True

    reinstated, _ = _quick_parameters("fx_pairs", "11_causal_dml", {"FORCE_RETRAIN": True})
    assert reinstated["FORCE_RETRAIN"] is True


def test_notebook_override_parameters_have_final_precedence() -> None:
    parameters, suffix = _quick_parameters(
        "sp500_equity_option_analytics",
        "11b_ipca",
        {"MAX_SYMBOLS": 12, "N_FACTORS": 2},
    )

    assert suffix == "ipca"
    assert parameters["MAX_SYMBOLS"] == 12
    assert parameters["N_FACTORS"] == 2


def test_etf_checkpoint_contract_parameters_come_from_notebook_overrides() -> None:
    """无论通过哪个名称传入，笔记本自己的覆盖项都应优先于快速默认值。

    etfs 的两本序列笔记本都已迁移到 research 边界，因此不再绑定 `MAX_SYMBOLS`、`N_EPOCHS`、
    `BATCH_SIZE` 或 `LOOKBACK`：窗口和批大小来自 preset，epoch 预算来自经过补丁的夹具 preset，
    总体和折数缩减则通过 `PREVIEW_REDUCTIONS` 传递。此处原本断言的是转换前的参数名，因此检查的只是
    `overrides.yaml` 中的值，而配置文件早已不再使用这些名称。

    这项测试实际要检查的是优先级——`_quick_parameters` 不会覆盖笔记本声明的值——因此现在改为检查
    每本笔记本实际声明的名称。
    """
    for stage, expected in {
        "09_dl_lstm": {"DEVICE": "cpu", "POPULATION_NAME": "etfs-lstm-preview"},
        "10_dl_tsmixer": {"DEVICE": "cpu", "POPULATION_NAME": "etfs-tsmixer-preview"},
    }.items():
        overrides = get_overrides(f"case_studies/etfs/{stage}")["parameters"]
        parameters, _ = _quick_parameters("etfs", stage, overrides)
        assert {key: parameters[key] for key in expected} == expected
        # The reduction survives _quick_parameters unchanged, and it is compared against what
        # the notebook itself declares rather than against a copy of it written down here.
        # Transcribing the value is what this test used to do and what the docstring above
        # describes going wrong: the two notebooks no longer reduce identically - 10_dl_tsmixer
        # dropped its max_symbols to fix its prediction dispersion - and a hardcoded mapping
        # fails on the fixture rather than on the behaviour.
        declared = overrides["PREVIEW_REDUCTIONS"]
        assert parameters["PREVIEW_REDUCTIONS"] == declared
        # 转换后的笔记本若不进行任何缩减，就会以错误 tier 运行 canonical 配置，
        # 而请求构造器会拒绝这种请求。值得断言的是这一不变量。
        assert declared, f"{stage} declares an empty PREVIEW_REDUCTIONS"
        assert not {"MAX_SYMBOLS", "N_EPOCHS", "BATCH_SIZE", "LOOKBACK"} & set(overrides)


@pytest.mark.parametrize(
    "stage",
    [
        "09_dl_lstm",
        "10_dl_tsmixer",
        "09a_lstm",
        "09b_patchtst",
        "11b_ipca",
        "11c_conditional_autoencoder",
    ],
)
def test_a_registering_stage_is_recognised_by_its_suffix(stage: str) -> None:
    """下方入口点断言会检查这六个阶段的登记情况。

    以前还会断言阶段与入口点之间的映射。现在映射已移除——每本笔记本都记录自己的文件主干名——因此
    只需检查该阶段的后缀是否会进入登记断言。若阶段未列入 ``_REGISTERING_SUFFIXES``，对应断言会跳过，
    而非失败；此处正是为了避免这种静默跳过。
    """
    match = STAGE_RE.match(stage)
    assert match is not None
    assert stage[len(match.group(0)) :] in _REGISTERING_SUFFIXES


# ---------------------------------------------------------------------------
# 测试收集
# ---------------------------------------------------------------------------


def _collect_model_notebooks() -> list[tuple[str, str, Path]]:
    """查找各案例研究中所有模型笔记本（阶段编号 >= 06）。

    按案例研究和阶段顺序返回 (case_study, stage_stem, notebook_path) 元组；同一阶段编号下，
    带字母后缀的生成笔记本排在不带字母的汇总笔记本之前。
    """
    tests = []
    for cs in CASE_STUDIES:
        cs_dir = PROD_CS_DIR / cs
        if not cs_dir.exists():
            continue
        for notebook in sorted(cs_dir.glob("[0-9][0-9]*_*.py"), key=stage_sort_key):
            if notebook.name.startswith("_"):
                continue
            match = STAGE_RE.match(notebook.name)
            if not match:
                continue
            stage_num = int(match.group(1))
            if stage_num < _MODEL_STAGE_MIN_BY_CASE.get(cs, _MODEL_STAGE_MIN):
                continue
            # 跳过非模型笔记本（回测、策略、诊断）
            suffix = notebook.stem[len(match.group(0)) :]
            if suffix in _EXCLUDED_SUFFIXES:
                continue
            tests.append((cs, notebook.stem, notebook))
    return tests


MODEL_TESTS = _collect_model_notebooks()


def test_collection_includes_us_firm_linear_stage() -> None:
    assert any(
        case_study == "us_firm_characteristics" and stage == "05_linear"
        for case_study, stage, _ in MODEL_TESTS
    )


def test_lettered_producers_sort_before_the_stage_aggregate() -> None:
    stages = [
        stage
        for case_study, stage, _ in MODEL_TESTS
        if case_study == "sp500_equity_option_analytics" and stage.startswith("11")
    ]

    assert stages == [
        "11a_pca",
        "11b_ipca",
        "11c_conditional_autoencoder",
        "11d_stochastic_discount_factor",
        "11e_supervised_autoencoder",
        "11_latent_factors",
    ]


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def isolated_model_output(tmp_path_factory):
    """创建带有生产数据符号链接的隔离输出目录。

    对每个案例研究，将生产案例目录中的只读目录（config/、features/、labels/）以符号链接方式接入，
    使模型笔记本能够读取上游制品。写入目标目录（run_log/、results/、models/）不使用符号链接，
    而由笔记本全新创建。

    返回临时根目录（作为 output_dir 传给 run_notebook，由它设置 ML4T_OUTPUT_DIR）。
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

    # 预置全局 preset 库（case_studies/config/{model_type}/*.yaml）。
    # load_configs() 会在 {case_dir.parent}/config/ 查找 preset；设置 ML4T_OUTPUT_DIR 后，
    # 该路径会映射到 test_root/config/。若不执行此步骤，所有加载 GBM/DL/TabDL/latent/causal preset
    # 的笔记本都会失败。
    global_config_src = PROD_CS_DIR / "config"
    global_config_dst = test_root / "config"
    if global_config_src.exists():
        shutil.copytree(global_config_src, global_config_dst)
        # 修改 preset，以缩短运行时间（2 个 epochs 等）
        from tests.conftest import _patch_presets_for_testing

        _patch_presets_for_testing(global_config_dst)

    return test_root


def absent_read_only_inputs(case_study: str) -> list[str]:
    """``isolated_model_output`` 未找到可供符号链接使用的只读输入。

    ``config/`` 受版本控制；``features/`` 和 ``labels/`` 不受版本控制：它们是阶段 01-05 的输出。
    维护者工作树通过 ``case_studies/<case study>/{features,labels}`` 符号链接访问
    ``~/ml4t/artifacts``。CI runner 没有这些目录（它们被 gitignore），新建工作树也没有；因此夹具
    不会链接任何内容，每本笔记本都会在首次读取时出现 "Missing prerequisites"。

    这曾导致 94 项失败，错误指明了笔记本名称，却没有一项与笔记本本身有关；整套测试若全因环境问题
    失败，就不会有人查看。缺少输入时应跳过测试，并在跳过理由中列出确切目录，以免被误认为笔记本正常运行。
    """
    prod = PROD_CS_DIR / case_study
    return sorted(subdir for subdir in ("features", "labels") if not (prod / subdir).exists())


def test_absent_read_only_inputs_reports_only_what_is_missing(tmp_path, monkeypatch) -> None:
    """两侧都要检查，因为跳过了已有输入比测试失败更糟。

    此处防止跳过条件永远为真：这样会让全部 94 次笔记本执行都因未运行而显示通过，却没有任何提示。
    """
    monkeypatch.setattr("tests.test_model_registry.PROD_CS_DIR", tmp_path)
    case = tmp_path / "demo_case"
    case.mkdir()
    assert absent_read_only_inputs("demo_case") == ["features", "labels"]
    (case / "features").mkdir()
    assert absent_read_only_inputs("demo_case") == ["labels"]
    (case / "labels").mkdir()
    assert absent_read_only_inputs("demo_case") == []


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

    # 将 Papermill 的单元格进度和笔记本 print() 输出写入日志文件。
    # Papermill 使用 "papermill" logger（而非 "papermill.execute"）记录单元格标记
    # 和捕获的输出。添加文件处理器后，无论 pytest 使用何种日志级别，内容都会写入本日志。
    handler = logging.FileHandler(LOG_PATH)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    for logger_name in ("papermill", "papermill.execute"):
        logger = logging.getLogger(logger_name)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # 不污染 pytest 捕获的输出


# ---------------------------------------------------------------------------
# 注册表辅助函数
# ---------------------------------------------------------------------------


def _query_registry(db_path: Path, table: str, where: str = "") -> list[dict]:
    """查询注册表，并将行作为字典返回。"""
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
    """返回注册表内容摘要，用于报告。"""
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
    """在隔离环境中运行模型笔记本，并核验注册表输出。

    步骤：
    1. 加载笔记本专属覆盖项（超时、参数、skip/gpu 标记）
    2. 与默认缩减参数（MAX_SYMBOLS=15、MAX_FOLDS=2）合并
    3. 通过 Papermill 执行，并将 ML4T_OUTPUT_DIR → 隔离的临时目录
    4. 断言运行成功完成
    5. 对 register=True 的笔记本，断言注册表条目存在
    """
    # --- 跳过与覆盖项处理 ---
    rel_path = notebook_path.relative_to(REPO_ROOT).with_suffix("")
    overrides = get_overrides(str(rel_path))

    if overrides.get("skip"):
        pytest.skip(overrides.get("skip_reason", "marked skip in overrides"))

    if absent := absent_read_only_inputs(case_study):
        pytest.skip(
            f"case_studies/{case_study}/ has no {', '.join(absent)} to read - stage 01-05 "
            "output, which a maintainer worktree reaches through a symlink into "
            "~/ml4t/artifacts and which no CI runner and no fresh worktree has"
        )

    reason = gpu_skip_reason(overrides)
    if reason:
        pytest.skip(reason)

    # --- 参数 ---
    # 先使用快速默认值，再保留笔记本专属的缩减设置。
    # 有些笔记本需要更宽的横截面或更长的窗口，
    # 才能使缩减运行保持科学有效。
    # 遇到未知参数时，Papermill 会发出警告但不会报错，因此可以注入全部参数，
    # 即使某本笔记本并未使用其中全部参数也无妨。
    parameters, suffix_p = _quick_parameters(
        case_study,
        stage,
        overrides.get("parameters", {}),
    )

    default_timeout = 600 if suffix_p in _LATENT_FACTOR_SUFFIXES else 300
    timeout = overrides.get("timeout", default_timeout)

    # --- 运行前记录注册表状态 ---
    # 通过测试框架解析，而非在此处指定：下方的 `research_preview=True` 会将已迁移的 Study 笔记本
    # 放入 preview tier，并将内容写到 `<workspace>/.preview`。若在本文件中指定 canonical 路径，
    # 快照和查询的就会是本次运行从未打开的数据库；即使笔记本已完成要求的所有登记，结果仍为空，
    # 并出现 "found no training run with entry_point=..."。
    registry_db = resolved_registry_path(
        notebook_path, isolated_model_output, case_study, research_preview=True
    )
    before = _registry_summary(registry_db)

    # --- 执行 ---
    result = run_notebook(
        py_path=notebook_path,
        parameters=parameters,
        timeout=timeout,
        output_dir=isolated_model_output,
        log_path=LOG_PATH,
        research_preview=True,
    )

    assert result["status"] == "ok", (
        f"\n{'=' * 70}\nFAILED: {case_study}::{stage}\n{'=' * 70}\n{result['error']}\n{'=' * 70}"
    )

    # --- 注册表断言（适用于会登记的笔记本） ---
    after = _registry_summary(registry_db)

    # 检查此笔记本是否预期会登记（按后缀匹配）
    stage_match = STAGE_RE.match(stage)
    suffix = stage[len(stage_match.group(0)) :] if stage_match else stage
    expects_registration = suffix in _REGISTERING_SUFFIXES

    if expects_registration:
        new_training = after["training_runs"] - before["training_runs"]
        new_predictions = after["prediction_sets"] - before["prediction_sets"]

        # 检查是否新增了条目，或更新了已有条目（upsert）。
        # 有些笔记本（例如 12_pca）会重新登记此前由笔记本（11_latent_factors）
        # 创建的配置，因此虽然净新增行数为 0，entry_points 仍可能更新。
        # 由于代码库正处于迁移中，两个字段会通过不同路径回答同一个问题。
        #
        # 未迁移的笔记本拥有自己的 runner，并传入文件主干名，该值会写入 `entry_point`。已迁移的笔记本
        # 会使用共享的模型族 runner，因此 `entry_point` 记录模块名——`case_studies.utils.linear`、
        # `case_studies.utils.latent_factors`——这是真实的代码位置，读者需要它来查找实现，也可以由
        # 多本笔记本共用。只有在每本笔记本都有自己的 runner 时，将文件主干名与该字段比较才成立；
        # 迁移后，所有案例研究中已迁移笔记本的断言都会静默失败。`notebook_path` 字段从名称上就能回答
        # “哪本笔记本”，迁移后的路径现在会填入该字段。
        #
        # 迁移期间同时接受两种情况，能让两条路径上的检查都有意义，
        # 而不是为了让已迁移笔记本通过，就使未迁移笔记本失败。
        #
        # 2026-08-25 已确定最终保留哪一侧：由 `entry_point` 保存笔记本文件主干名。迁移后的模型族
        # runner 会将文件主干名而非模块名写入该列；run-log 重置后也会重新填充此列。因此最后一本
        # 笔记本完成迁移后，应移除 `json_extract(runtime_json, ...)` 这一侧，而不是 `entry_point`。
        #
        # 此注释的旧版本基于“`notebook_path` 从名称上就能回答哪本笔记本”而得出相反结论。最终选择
        # 保留另一侧，是因为无论哪个名字更好读，用两个字段回答一个问题才是缺陷：`entry_point` 是列，
        # 查询时无需深入 JSON 对象；若两者都保留，已迁移的生成方以 JSON 字段为准，未迁移的生成方以
        # 列为准——这种分裂会一直延续到所有记得缘由的人都离开为止。
        #
        # 在此之前两侧都保留。只断言 `entry_point` 会导致每个案例研究中已迁移笔记本的检查都静默失败；
        # 而代码库仍处于迁移中：在 us_firm_characteristics 中测得，141 条训练记录的 `entry_point`
        # 都是 NULL，另有 37 条已将文件主干名写入 `runtime_json.notebook_path`。
        #
        # CI 夹具注册表与生产注册表的 `entry_point` 会一直存在差异，但两者都没有损坏。代码修复不会回填：
        # 重新运行时，拟合因身份一致而跳过，不会写入新行，因此修复前的行仍为 NULL；只有重置 run-log
        # 后才会重新填充此列。夹具会重新生成并包含该值；生产注册表则同时保留修复前后的记录。查询此字段时，
        # 必须知道自己使用的是哪一个注册表。
        #
        # 使用 `json_extract` 而非列：`notebook_path` 是来源信息，保存在 `runtime_json` 中，
        # `registry/specs.py:_V2_PROVENANCE_FIELDS` 会将其排除在训练身份之外，因此记录它不会改变哈希。
        # 注册表缺失时应在此处失败，而不是读作空结果集；这与下方断言遵循同一规则：静默不能被误认为通过。
        assert registry_db.exists(), (
            f"{case_study}::{stage} expects to register but wrote no registry under "
            f"{isolated_model_output}"
        )
        expected_notebook = stage
        runs = _query_registry(
            registry_db,
            "training_runs",
            f"json_extract(runtime_json, '$.notebook_path') = '{expected_notebook}' "
            f"OR entry_point = '{expected_notebook}'",
        )
        # 若两个字段都未标明此笔记本，断言应失败而非跳过。来源字段未设置却被视作“未检查”，
        # 使 entry_point 这一侧的断言在整个迁移期间都未能发现问题；此处断言的目的正是捕获
        # 停止登记的笔记本。
        assert runs, (
            f"{case_study}::{stage} registered no training run naming itself: no row has "
            f"runtime_provenance['notebook_path'] or entry_point equal to '{expected_notebook}'"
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

            if case_study == "etfs" and notebook_path.stem == "09_dl_lstm":
                db = sqlite3.connect(str(registry_db))
                try:
                    checkpoints = {
                        row[0]
                        for row in db.execute(
                            """
                            SELECT ps.checkpoint_value
                            FROM prediction_sets ps
                            JOIN training_runs tr USING (training_hash)
                            WHERE tr.entry_point = '09_dl_lstm'
                              AND ps.split = 'validation'
                            """
                        )
                    }
                finally:
                    db.close()
                assert {5, 6}.issubset(checkpoints), checkpoints
            # 应是 `10_dl_tsmixer`，而不是 `dl_tsmixer`。迁移前 runner 写入的是模型族名称；现在笔记本向
            # `open_study` 声明 `entry_point="10_dl_tsmixer"`，正如上方
            # `test_a_registering_stage_is_recognised_by_its_suffix` 所述，这是所有登记笔记本都会记录的文件主干名。
            # 映射移除后，这个字面值仍保持不变，却没有被发现，因为没有任务运行此测试：由于缺少 runner 所需的
            # 01-05 阶段输入，测试会在上方跳过；因此 `.github/ci/unit-test-quarantine.txt` 会取消选择它，
            # 而不是让所有参数化项目都变成跳过。2026-09-12 对 etfs 生产注册表的测量结果为：
            # `10_dl_tsmixer` 有 2 行，`dl_tsmixer` 有 0 行，所以查询会返回空集，下面的 `issubset` 必然失败；
            # 这会发生在首次真正运行该测试的机器上。
            if case_study == "etfs" and notebook_path.stem == "10_dl_tsmixer":
                db = sqlite3.connect(str(registry_db))
                try:
                    checkpoints = {
                        row[0]
                        for row in db.execute(
                            """
                            SELECT ps.checkpoint_value
                            FROM prediction_sets ps
                            JOIN training_runs tr USING (training_hash)
                            WHERE tr.entry_point = '10_dl_tsmixer'
                              AND ps.split = 'validation'
                            """
                        )
                    }
                finally:
                    db.close()
                assert {1, 2}.issubset(checkpoints), checkpoints
        else:
            print(
                f"\n  Registry OK: {len(runs)} training_runs naming "
                f"'{expected_notebook}' (upserted, no net new rows)"
            )
    else:
        # 不进行登记的笔记本——只报告运行结果
        new_training = after["training_runs"] - before["training_runs"]
        if new_training > 0:
            print(
                f"\n  Note: {stage} created {new_training} training_runs "
                f"(not in _REGISTERING_NOTEBOOKS set — consider adding)"
            )
        else:
            print("\n  OK (no registry writes expected)")
