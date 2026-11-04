"""ML4T 测试套件的 pytest fixture。

两种运行模式：
1. CI（GHA）：ML4T_DATA_PATH 指向预先抽样的真实数据（来自私有仓库）。
   populated_data_dir 直接返回该路径，无须生成合成数据。
2. 本地开发：ML4T_DATA_PATH 指向完整的生产数据或测试数据。
"""

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests.preset_patches import _patch_presets_for_testing, _trim_label_configs

REPO_ROOT = Path(__file__).parent.parent

# 需要将 config/setup.yaml 写入测试输出目录的案例研究 ID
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


# 由 ``seeded_output_dir`` 设置，供下方的逐测试恢复逻辑读取会话主动设置的值，
# 而不是将其回退。
_SESSION_OUTPUT_DIR: str | None = None

# 捕获会话启动时的 ``ML4T_OUTPUT_DIR``。此操作发生在本模块导入期间；此时根目录下的 conftest
# 正在导入，测试模块尚未收集，任何测试函数或 fixture 也还没有机会写入该变量。
#
# ``seeded_output_dir`` 的作用域是 session，并会读取*当前*环境，因此整个会话用于播种和发布的目录，
# 取决于哪个测试先触发该 fixture。到那时，该测试的所有更高作用域 fixture 都已完成设置，
# ``restore_output_root`` 看不到它们：它的作用域是 function，因此它捕获 ``before`` 时，
# 这些 fixture 已经运行完，而它会原样恢复它们留下的泄漏值。因此，任何会写入 ``ML4T_OUTPUT_DIR`` 的
# module 或 session 级 fixture 都可能把自己的 ``tmp_path`` 交给整个会话，导致后续消费者到一个
# 已结束测试所属的临时目录中查找产物，出现“磁盘上存在，但报告为缺失”的情况；而该测试单独运行时却能通过。
#
# 这里仍服务于 CI 的合法调用场景：CI 会在 pytest 启动前导出 ``ML4T_OUTPUT_DIR``（工作流级别的
# ``.github/workflows/test.yml`` 会设置该变量）。导入时该值已存在并会被捕获，因此 CI 路径不变。
_STARTING_OUTPUT_DIR: str | None = os.environ.get("ML4T_OUTPUT_DIR")


def starting_output_dir() -> str | None:
    """返回会话启动时的 ``ML4T_OUTPUT_DIR``；若启动时未设置，则返回 ``None``。"""
    return _STARTING_OUTPUT_DIR


@pytest.fixture(autouse=True)
def restore_output_root():
    """确保测试结束后 ML4T_OUTPUT_DIR 不再指向该测试自己的 tmp_path。

    ``Study.activate()`` 会为整个进程设置 ML4T_OUTPUT_DIR，并缓存所设置的根目录。笔记本需要这种行为，
    但它也会导致测试集依赖运行顺序：最后一个调用 activate 的测试会让之后的测试都到 pytest 已删除的
    tmp_path 下解析 ``config/setup.yaml``。

    2026-08-24 的测量结果：``tests/test_sweep_config_seam.py`` 单独运行时通过 22 项；
    若在 ``tests/test_sp500_options_research.py`` 之后运行，则有 19 项因
    ``FileNotFoundError: .../test_official_population_is_sn0/workspace/
    us_firm_characteristics/config/setup.yaml`` 失败。已有 6 个测试文件在模块级调用
    ``os.environ.pop("ML4T_OUTPUT_DIR", None)`` 来处理此问题；每个文件只能保护自己，
    而且只能应对较早运行的文件留下的泄漏值。

    必须同时清除模块级缓存和环境变量。如果传入的根目录与上次设置的值相同，``activate()`` 会跳过写入；
    因此，只恢复环境变量会导致之后对相同根目录的激活悄然失效。
    """
    before = os.environ.get("ML4T_OUTPUT_DIR")
    yield
    target = _SESSION_OUTPUT_DIR if _SESSION_OUTPUT_DIR is not None else before
    if os.environ.get("ML4T_OUTPUT_DIR") == target:
        return
    if target is None:
        os.environ.pop("ML4T_OUTPUT_DIR", None)
    else:
        os.environ["ML4T_OUTPUT_DIR"] = target
    # 仅当 workspace 模块已导入时才操作：否则会将 research 包引入测试集中的每个测试。
    workspace = sys.modules.get("case_studies.research.workspace")
    if workspace is not None:
        workspace._ACTIVE_OUTPUT_ROOT = None
        workspace._clear_root_sensitive_caches()


def generated_env_contents(repo_root: Path, environ: Mapping[str, str]) -> str:
    """根据当前环境确定生成的 ``.env`` 文件应包含哪些内容。

    只写入用户实际选择的数据路径。如果此前未设置其他值，``sitecustomize.py`` 会将 ML4T_DATA_PATH
    设为 ``<repo>/data``，并将其标记为默认值；若把这个路径写入 ``.env``，默认值就会变成显式设置，
    并被 ``_resolve_data_path()`` 的第 2 步返回，从而覆盖已填充数据的 test-data checkout，
    让干净克隆中的所有数据依赖型笔记本测试悄悄跳过。
    """
    lines = [f"ML4T_PATH={repo_root}\n"]
    data_path = environ.get("ML4T_DATA_PATH")
    if data_path and not environ.get("ML4T_DATA_PATH_IS_DEFAULT"):
        lines.append(f"ML4T_DATA_PATH={data_path}\n")
    return "".join(lines)


@pytest.fixture(scope="session", autouse=True)
def ci_env_setup():
    """在 CI 中运行（即外部已设置 ML4T_DATA_PATH）时创建 .env 文件。

    utils/config.py 要求 .env 文件存在。
    在 CI 中，工作流会设置环境变量，但仍需创建 .env 文件，以免导入时出现 FileNotFoundError。
    """
    env_file = REPO_ROOT / ".env"
    created = False

    if not env_file.exists():
        env_file.write_text(generated_env_contents(REPO_ROOT, os.environ))
        created = True

    yield

    # 清理由 CI 创建的 .env 文件（不留下临时产物）
    if created and env_file.exists():
        env_file.unlink()


def _holds_datasets(path: Path) -> bool:
    """如果数据目录在文档所述的任一层级包含 parquet 文件，则返回 True。

    此处与 ``sitecustomize._has_datasets`` 使用相同的判断，原因也相同：Git 会跟踪 ``data/`` 中的
    ``config.yaml`` 和 ``download.py``，但其中所有 parquet 文件都被 gitignore；因此，目录存在且非空，
    并不能说明其中有可读取的数据。
    """
    return any(next(path.glob(p), None) for p in ("*/*.parquet", "*/*/*.parquet"))


def _resolve_data_path() -> Path | None:
    """从环境变量、.env 文件或默认位置查找 ML4T_DATA_PATH。

    pytest-xdist 的 worker 可能不会继承父进程设置的环境变量，因此还要检查 .env 文件和常见的测试数据位置。
    """
    # 1. 显式环境变量（适用于单进程 pytest 和 CI）。
    #    如果此前未设置其他值，sitecustomize.py 会将 ML4T_DATA_PATH 设为 <repo>/data，
    #    并标记为默认值。此处不能优先采用该默认值：被跟踪的 data/ 目录始终非空，
    #    采用它会覆盖下方已填充数据的 test-data checkout，并悄悄跳过所有数据依赖型笔记本测试。
    #    第 4 步会用真正的判据——路径中是否包含 parquet 文件——检查该目录。
    env_path = os.environ.get("ML4T_DATA_PATH")
    if env_path and not os.environ.get("ML4T_DATA_PATH_IS_DEFAULT"):
        p = Path(env_path).expanduser().resolve()
        if p.exists() and any(p.iterdir()):
            return p

    # 2. 从 .env 文件读取（适用于 xdist worker）。
    #    此处同样不能仅以目录非空作为判据，原因与第 1 步相同：如果 .env 指向仓库自己的 data/，
    #    跟踪在 Git 中的目录骨架会让它通过检查，重新引入上方标记和第 4 步 glob 要阻止的问题。
    #    CI 会手动写入这样的 .env，因此在那里会执行此分支。
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("ML4T_DATA_PATH") and "=" in line:
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val and not val.startswith("#"):
                    p = Path(val).expanduser().resolve()
                    if _holds_datasets(p):
                        return p

    # 3. 常见的 test-data 仓库位置
    test_data = Path.home() / "ml4t" / "test-data" / "data"
    if test_data.exists() and (test_data / "etfs").exists():
        return test_data

    # 4. 默认位置：仓库自己的 data/ 目录
    repo_data = REPO_ROOT / "data"
    if repo_data.exists() and any(repo_data.glob("*/*.parquet")):
        return repo_data

    return None


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory):
    """返回测试使用的数据目录。

    从环境变量、.env 文件、常见的 test-data 仓库位置或仓库自己的 data/ 目录解析 ML4T_DATA_PATH。
    兼容 pytest-xdist。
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
    """返回已填充测试数据的数据目录。

    如果 ML4T_DATA_PATH 指向已填充数据的目录（例如通过 GHA checkout 得到的
    ml4t/third-edition-test-data），则直接返回该目录。
    """
    if (test_data_dir / "etfs" / "market" / "etf_universe.parquet").exists():
        return test_data_dir

    pytest.skip("No test data available. Set ML4T_DATA_PATH or run in CI.")


def _resolve_intermediates_root() -> Path | None:
    """返回预计算的流水线中间产物所在目录；若不存在则返回 ``None``。

    按顺序检查两个候选位置，因为此函数在两种环境中的路径布局不同：先查解析出的数据路径旁边
    （这是 CI 使用的 test-data 仓库布局，checkout 位于 workspace 下），再查工作站上的常见路径。
    只检查第一个位置，会漏掉 ``ML4T_DATA_PATH`` 指向规范 Dropbox 数据根目录的工作站，因为其父目录中没有中间产物；
    只检查第二个位置，则会漏掉所有 CI runner。下方的播种 fixture 一直同时检查这两个位置；
    ``intermediates_dir`` 过去只查了第一个位置，因此使用该 fixture 的测试在任何环境下都会跳过。
    """
    data_path = _resolve_data_path()
    candidates = []
    if data_path:
        candidates.append(Path(data_path).parent / "intermediates")
    candidates.append(Path.home() / "ml4t" / "test-data" / "intermediates")
    for candidate in candidates:
        if candidate.exists() and any(candidate.iterdir()):
            return candidate
    return None


@pytest.fixture(scope="session")
def intermediates_dir(test_data_dir):
    """返回预计算流水线中间产物所在的目录。

    运行后续章节（Ch11+）时，需要从流水线阶段读取 labels/features。这些内容已预先计算并存储在 test-data 仓库中。

    请求 ``test_data_dir`` 是为了它的副作用——将解析出的数据路径写入 ``ML4T_DATA_PATH``，供本会话其余部分使用——
    而不是为了触发跳过；它不会跳过测试（负责跳过的是 ``populated_data_dir`` fixture）。路径本身来自
    ``_resolve_intermediates_root``，播种 fixture 也使用这个函数。
    """
    return _resolve_intermediates_root()


SEEDED_SUBDIRS = ("features", "labels", "evaluation", "run_log", "results", "benchmark")


def seed_case_study_intermediates(src: Path, dst: Path) -> None:
    """让 ``dst`` 仅包含某个案例研究 fixture 提供的中间产物。

    直接替换，不只填补缺口。CI 每次都会将 fixture checkout 到干净容器中；此前，在已有
    ``ML4T_OUTPUT_DIR`` 上重新运行某个 lane 时，会保留前次运行留下的内容。对于
    ``run_log/registry.db``，这意味着所有训练运行、预测集和回测记录都会被保留。随后，笔记本解析到的身份
    既不在 fixture 中，也不在生产数据中，因此同一段代码在本地和 CI 中会产生不同的失败列表。

    无论 fixture 是否仍提供对应源目录，都会删除目标子目录。如果 fixture 已不再提供该目录，
    其中遗留的内容恰恰不会再被任何东西覆盖。

    ``src`` 中还包含顶层文件（``etfs/eligibility.csv``、``protocol.yaml``、
    ``baseline_checkpoint.yaml``），下游笔记本会通过 ``get_case_study_dir()`` 读取这些文件，
    因此也要复制它们。
    """
    for subdir in SEEDED_SUBDIRS:
        src_sub = src / subdir
        dst_sub = dst / subdir
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        if src_sub.exists():
            shutil.copytree(src_sub, dst_sub)

    for item in src.iterdir():
        if item.is_file():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dst / item.name)


GENERATED_CASE_DIRS = ("features", "labels", "run_log")


def _checkout_shaped_release_root(output_dir: Path) -> Path:
    """创建一个形状与干净 checkout 相同的发布树，供测试 harness 读取规范数据。

    `open_study` 会以 release root 为基准解析规范数据，原先默认使用 `REPO_ROOT`。在维护者的 worktree 中，
    `case_studies/<cs>/run_log` 通过符号链接指向 `~/ml4t/artifacts`，因此 harness 会把机器上已发布的目录清单
    叠加到隔离 workspace 中。对刚播种的 fx_pairs fixture 测量时，workspace 中有 23 条目录记录，
    但读取到了 749 条；而没有该符号链接的 CI runner 只读取播种进去的 23 条记录。相同代码在两处读取了不同的行，
    因此本地通过不能证明 CI 通过，本地失败也不能证明 CI 失败。导致差异的读取确实发生过：回测选中了 fixture 中没有的
    两个已发布预测，注册了它们的身份，随后阶段又因 workspace 中没有 ``predictions.parquet`` 副本而失败。

    因此，harness 会使用自己的 release root，只包含 checkout 中已有的内容——`config/` 和受 Git 跟踪的顶层文件——
    并且与 checkout 一样不包含 `run_log`。release root 不会用于读取其他内容：目录清单会读取
    `<release case dir>/run_log`，`create_experiment` 会读取 `config/`，笔记本加载的所有内容则会经过
    `get_case_study_dir()`，并沿用 ML4T_OUTPUT_DIR。

    使用符号链接而不是副本，因此每个会话无需额外复制，也不会偏离它所镜像的目录树。
    """
    release = output_dir / ".release"
    cases = release / "case_studies"
    cases.mkdir(parents=True, exist_ok=True)
    source_root = REPO_ROOT / "case_studies"
    shared = cases / "config"
    if not shared.exists() and (source_root / "config").is_dir():
        shared.symlink_to(source_root / "config", target_is_directory=True)
    for cs_id in CASE_STUDY_IDS:
        source = source_root / cs_id
        if not source.is_dir():
            continue
        target = cases / cs_id
        target.mkdir(exist_ok=True)
        for entry in source.iterdir():
            if entry.name in GENERATED_CASE_DIRS or entry.name.startswith("."):
                continue
            if entry.is_dir() and entry.name != "config":
                continue
            link = target / entry.name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(entry, target_is_directory=entry.is_dir())
    return release


@pytest.fixture(scope="session")
def seeded_output_dir(tmp_path_factory):
    """会话级输出目录，其中会预先写入案例研究配置文件。

    通过 get_case_study_dir() 读取案例研究 setup.yaml 的章节笔记本，需要这些配置文件存在，
    即使 ML4T_OUTPUT_DIR 将写入位置重定向到临时目录也一样。此 fixture 会将真实配置文件复制到测试输出目录，
    以便笔记本能够找到它们。

    使用 pytest-xdist 时，每个 worker 都会获得自己的子目录，以避免多个 worker 同时播种时在
    shutil.rmtree/copytree 上发生竞争。

    基础路径来自 :data:`_STARTING_OUTPUT_DIR`，而不是当前环境。此 fixture 的作用域是 session，
    会在首个需要它的测试运行到相应位置时执行；因此，此处读取环境变量会接收较早测试或更高作用域 fixture
    留下的值，详见该常量旁的说明。
    """
    base_dir = _STARTING_OUTPUT_DIR
    if base_dir:
        # 使用 xdist 时，追加 worker ID 以避免竞争
        worker_id = os.environ.get("PYTEST_XDIST_WORKER", "")
        if worker_id:
            output_dir = Path(base_dir) / f"worker_{worker_id}"
        else:
            output_dir = Path(base_dir)
    else:
        output_dir = tmp_path_factory.mktemp("ml4t_output")

    # 设置环境变量，让笔记本使用当前 worker 的输出目录
    global _SESSION_OUTPUT_DIR
    os.environ["ML4T_OUTPUT_DIR"] = str(output_dir)
    _SESSION_OUTPUT_DIR = str(output_dir)

    # 再设置一个不同于 REPO_ROOT 的 release root，使此处打开的 study 与 CI runner 读取相同的规范数据行。
    # 参见 _checkout_shaped_release_root。
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ML4T_RELEASE_ROOT"] = str(_checkout_shaped_release_root(output_dir))

    cs_root = REPO_ROOT / "case_studies"

    # 复制每个案例研究的配置文件（setup.yaml、训练菜单、回测预设等）
    for cs_id in CASE_STUDY_IDS:
        src_config_dir = cs_root / cs_id / "config"
        if not src_config_dir.exists():
            continue
        dst_config_dir = output_dir / cs_id / "config"
        if dst_config_dir.exists():
            shutil.rmtree(dst_config_dir)
        shutil.copytree(src_config_dir, dst_config_dir)
        _trim_label_configs(dst_config_dir)

    # 复制全局模型预设（case_studies/config/），以便 load_configs() 能找到它们。
    # load_configs() 会在 {case_dir.parent}/config/{model_type}/*.yaml 查找预设。
    # 使用副本（而不是符号链接），以便为快速测试修改预设。
    global_config_src = cs_root / "config"
    global_config_dst = output_dir / "config"
    if global_config_src.exists():
        if global_config_dst.exists():
            shutil.rmtree(global_config_dst)
        shutil.copytree(global_config_src, global_config_dst)
        _patch_presets_for_testing(global_config_dst)

    # 从 test-data 仓库复制流水线中间产物（features、labels、run_log）。
    # 这些内容已预先计算，因此下游笔记本（Ch11+）无须先运行完整流水线即可执行。
    # 在 data 旁边的目录（test-data 仓库布局）或常见路径中查找中间产物。
    data_path = _resolve_data_path()
    intermediates_root = _resolve_intermediates_root()
    if intermediates_root and intermediates_root.exists():
        for cs_id in CASE_STUDY_IDS:
            src = intermediates_root / cs_id
            if not src.exists():
                continue
            dst = output_dir / cs_id
            seed_case_study_intermediates(src, dst)
            # 模式协调：test-data 中的预测 parquet 使用旧列名（y_score / y_true / fold_id）生成。
            # 生产注册表使用 (prediction / actual / fold)。在原位置重命名，使通过 get_case_study_dir()
            # 读取的笔记本看到规范名称，无须为每本笔记本添加兼容层。
            preds_root = dst / "run_log" / "predictions"
            if preds_root.exists():
                _migrate_predictions_schema(preds_root)

    # 复制非案例研究中间产物（按章节划分的 fixture）。
    # 下游教学笔记本需要这些中间产物，但它们不属于各案例研究的流水线
    # （例如 Ch16 信号比较、Ch20 合成数据）。
    if intermediates_root and intermediates_root.exists():
        for extra_id in ["ch16_signal_method_comparison", "ch20_synthesis"]:
            src = intermediates_root / extra_id
            if not src.exists():
                continue
            dst = output_dir / extra_id
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    # 播种最小结果 fixture，使下游笔记本（潜在因子、DL、回测）无需依赖上游执行即可找到基准结果。
    # 这些 fixture 用于补足中间产物未提供的内容（例如 Ch25 演示预测、Ch15 因果 JSON、合成注册表条目）。
    from tests.fixtures.seed_results import seed_results

    seed_results(output_dir, CASE_STUDY_IDS)

    # 故意不向 preview root 播种。`Study.activate()` 只会将 `labels` 和 `features` 链接到 preview case 目录，
    # 并在那里打开一个空注册表。曾考虑也向该根目录播种，以便只读下游笔记本找到候选索引。
    # 在 etfs 上测量后发现，这样弊大于利：播种行会落在与 preview run 实际拟合的预测相同的
    # `(split, family, label)` 覆盖组中，但无法胜出——播种产物包含 60 个日期，拟合结果包含 447–483 个日期——
    # 因此 `full_coverage_prediction_sql` 两者都不纳入，`14_backtest` 也会拒绝排名。
    # preview root 保持为空时，`13_model_analysis` 仍会通过，也不会触发该拒绝。
    #
    # 如果笔记本在 preview 下确实没有可读取内容，就应如实说明；第 14 至 18 章的拒绝逻辑已经这样处理。

    # 面向读者的加密货币工作流会将已播种的案例目录作为 Study workspace 打开。
    # 显式标记该 fixture 根目录，避免 Study.open 将其误认为无关目录，并确保 preview 输出仍位于当前测试 worker 的输出根目录下。
    crypto_root = output_dir / "crypto_perps_funding"
    (crypto_root / ".study.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "case_study": "crypto_perps_funding",
                "baseline_source_commit": "test-fixture",
                "baseline_manifest_sha256": "test-fixture",
                "fixture": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    # 为 AQR 因子数据创建符号链接，使 AQRFactorProvider 能在 ~/ml4t/data/aqr_factors 找到它
    aqr_src = data_path.parent / "data" / "factors" / "aqr" if data_path else None
    if aqr_src is None:
        aqr_src = Path.home() / "ml4t" / "test-data" / "data" / "factors" / "aqr"
    aqr_dst = Path.home() / "ml4t" / "data" / "aqr_factors"
    if aqr_src.exists() and not aqr_dst.exists():
        aqr_dst.parent.mkdir(parents=True, exist_ok=True)
        aqr_dst.symlink_to(aqr_src)

    return output_dir


# _patch_presets_for_testing 和 _trim_label_configs（在上方导入），以及前者读取的
# _TEST_PRESET_PATCHES 表，都位于 tests/preset_patches.py。tests/generate_intermediates.py 也会导入该模块；
# 该脚本可以在未安装 pytest 的情况下独立运行，因此这些内容不能放在本模块中。
# 直到 2026-07-30，_trim_label_configs 都在此处保留了一份重复实现；generate_intermediates.py 中的副本
# 对错误目录执行 glob，因此没有裁剪任何内容。

_PREDICTION_COL_RENAMES = {
    "y_score": "prediction",
    "y_true": "actual",
    "fold_id": "fold",
}


def _migrate_predictions_schema(preds_root: Path) -> None:
    """将 test-data 预测列重命名为生产环境的规范模式。

    test-data parquet 使用旧列名（y_score / y_true / fold_id）生成，而生产注册表使用
    (prediction / actual / fold)。遍历一次已播种的预测目录即可避免为每本笔记本添加兼容层，
    同时仍由 test-data 仓库按自身节奏管理数据，不在此处修改其源文件。
    """
    import polars as pl

    for parquet in preds_root.rglob("predictions.parquet"):
        cols = pl.read_parquet(parquet, n_rows=0).columns
        renames = {old: new for old, new in _PREDICTION_COL_RENAMES.items() if old in cols}
        if not renames:
            continue
        df = pl.read_parquet(parquet).rename(renames)
        df.write_parquet(parquet)


# ---------------------------------------------------------------------------
# GPU 标记——根据 overrides 在收集阶段应用 `@pytest.mark.gpu`。
# 用法：pytest -m gpu（仅 GPU）| pytest -m "not gpu"（仅 CPU）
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
    """根据 overrides.yaml 中的标志为测试项添加标记。"""
    from tests.pm_helpers import (
        TIER_ON_DEMAND,
        TIER_WEEKLY,
        get_overrides,
        get_reruns,
        get_tier,
    )

    # pytest-rerunfailures 提供 @pytest.mark.flaky(reruns=N)。在此检测一次，
    # 以便 Step 2 加入该依赖后，自动启用逐笔记本重跑。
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
# 增量保存结果——每个测试结束后写入 JSONL，确保进程被终止后仍能保留结果。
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
    """每个测试完成后，将其结果写入 JSONL。"""
    if report.when != "call" and not (report.when == "setup" and report.skipped):
        return

    start = _test_start_times.pop(report.nodeid, 0)
    duration = report.duration if hasattr(report, "duration") else 0

    outcome = report.outcome  # "passed"、"failed" 或 "skipped"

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


@pytest.fixture(autouse=True)
def _restore_output_root():
    """恢复测试可能重定向过的进程级输出根目录。

    ``Study.open``/``Study.activate`` 会设置 ``ML4T_OUTPUT_DIR`` 和
    ``workspace._ACTIVE_OUTPUT_ROOT``；如果测试留下的任一值仍指向自己的 tmp_path，
    worker 后续所有测试都会让 ``get_case_study_dir`` 在该目录下解析。

    这里选择恢复而不是删除变量：``seeded_output_dir`` 的作用域是 session，且只写入一次每个 worker 的路径；
    因此，若 teardown 删除该变量，整个 worker 后续测试都无法再读取它。之后通过 ``get_case_study_dir``
    解析路径的模块会转而读取已提交的 ``case_studies/`` 目录树，而不是已播种的输出目录。
    这段逻辑集中放在此处，而不是分别放到各模块中，因为过去曾出现 13 份实现彼此不一致的情况。
    """
    # 对于安装 session 值的测试，`previous` 不会是 None。session 级 fixture 会先于 function 级 fixture 设置，
    # 所以此处读取时 `seeded_output_dir` 已经写入变量；对于该测试，下方的 pop 分支不可达。
    # 2026-09-15 的测量在移除两个模块遮蔽、且此文件未改动时进行：该值在首次 teardown 及后续每次 teardown 后都保留。
    # 曾观察到该值被 pop 的跟踪记录是在仍有遮蔽时采集的，被 pop 的是遮蔽值。
    previous = os.environ.get("ML4T_OUTPUT_DIR")
    yield
    if previous is None:
        os.environ.pop("ML4T_OUTPUT_DIR", None)
    else:
        os.environ["ML4T_OUTPUT_DIR"] = previous
    # 从 sys.modules 读取，而不是导入。只有该模块持有需要重置的状态，因此从未导入它的测试没有状态需要重置；
    # 若在此处导入，则本次运行的每个测试都要承担这次导入的开销。`case_studies.research` 会导入
    # `utils.config`；当 ML4T_DATA_PATH 指向不存在的目录时，导入阶段会抛出 FileNotFoundError。
    # `test-unit` job 正处于这种环境：它不会 checkout test-data，而且其 Chapter 21 步骤不会覆盖工作流级路径。
    # 若 autouse fixture 执行该导入，该步骤中每项测试都会在 teardown 时出错——70 项通过、70 项报错——
    # 即使这些测试并不读取磁盘内容。
    workspace = sys.modules.get("case_studies.research.workspace")
    if workspace is None:
        return
    workspace._ACTIVE_OUTPUT_ROOT = None
    workspace._clear_root_sensitive_caches()


@pytest.fixture
def clean_env():
    """提供干净的环境，并在测试后恢复原环境。"""
    saved_env = os.environ.copy()
    yield os.environ
    os.environ.clear()
    os.environ.update(saved_env)


@pytest.fixture
def tmp_repo(tmp_path):
    """将 ``REPO_ROOT`` 的替代目录初始化为真实 Git 仓库。

    为笔记本盖章时会保存其引用的 blob——``source_py_blob`` 用于让后续命令取回该 blob 并比较代码单元；
    如果只记录哈希而不保存对象，记录的就是一个不存在的对象。保存 blob 需要仓库作为存储位置，
    因此，将 ``REPO_ROOT`` 指向某个目录的测试必须将其设为一个仓库。

    通过 ``pytestmark = pytest.mark.usefixtures("tmp_repo")`` 在各模块中按需启用，而不是设为 autouse，
    这样其余测试无需为从不读取的 ``git init`` 承担开销。
    """
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    return tmp_path
