"""ML4T Notebook 的章节路径与数据路径管理。

本模块提供：
1. CHAPTERS：章节编号到目录名的规范注册表
2. get_chapter_dir()：类型安全的章节路径访问
3. get_case_study_dir()：集中式案例研究产物存储
4. get_output_dir()：章节本地输出（非案例研究数据）
5. CH01-CH27：可直接导入的章节路径常量

命名约定：
- 数据集 ID： etf, crypto, futures, fx, equities_us, equities_nasdaq100, options_sp500
- 策略 ID： etfs, crypto_perps_funding, cme_futures, fx_pairs, us_equities_panel,
                nasdaq100_microstructure, sp500_equity_option_analytics, sp500_options,
                us_firm_characteristics

用法：
    from utils.paths import get_case_study_dir

    # 在第 7 章写入特征
    CASE_DIR = get_case_study_dir("etfs")
    features.write_parquet(CASE_DIR / "features" / "features.parquet")

    # 在第 9 章读取特征
    CASE_DIR = get_case_study_dir("etfs")
    features = pl.read_parquet(CASE_DIR / "features" / "features.parquet")
    predictions.write_parquet(CASE_DIR / "models" / "linear" / "predictions.parquet")

    # 章节本地输出，供基准测试和演示使用，不用于案例研究
    from utils.paths import get_output_dir
    OUTPUT_DIR = get_output_dir(7, "benchmark_results")
"""

import os
from pathlib import Path

# =============================================================================
# 核心路径
# =============================================================================

REPO_ROOT = Path(__file__).parent.parent.resolve()

# 同一个根目录，但不跟随符号链接。`--case-study` 工作树通过符号链接接入大型状态数据，
# 包括 `run_log/`、`features/`、`labels/`，因此经这些链接位于仓库内的路径，
# 解析后会指向仓库外的规范产物存储。必须先尝试按原始路径写法计算相对路径，再解析链接。
_REPO_ROOT_AS_WRITTEN = Path(os.path.abspath(Path(__file__).parent.parent))

# =============================================================================
# 章节注册表，唯一权威来源
# =============================================================================

CHAPTERS: dict[int, str] = {
    1: "01_process_is_edge",
    2: "02_financial_data_universe",
    3: "03_market_microstructure",
    4: "04_fundamental_alternative_data",
    5: "05_synthetic_data",
    6: "06_strategy_definition",
    7: "07_defining_the_learning_task",
    8: "08_financial_features",
    9: "09_model_based_features",
    10: "10_text_feature_engineering",
    11: "11_ml_pipeline",
    12: "12_gradient_boosting",
    13: "13_dl_time_series",
    14: "14_latent_factors",
    15: "15_causal_estimation",
    16: "16_strategy_simulation",
    17: "17_portfolio_construction",
    18: "18_transaction_costs",
    19: "19_risk_management",
    20: "20_strategy_synthesis",
    21: "21_rl_execution_hedging",
    22: "22_rag_financial_research",
    23: "23_knowledge_graphs",
    24: "24_autonomous_agents",
    25: "25_live_trading",
    26: "26_mlops_governance",
    27: "27_systematic_edge",
}

# 子章节（不属于主线序列）
SUB_CHAPTERS: dict[str, str] = {}

# 策略 ID，第 3 层命名
# 2026-02-12 更新，以匹配 case_studies/ 目录结构
STRATEGY_IDS = frozenset(
    {
        "etfs",
        "crypto_perps_funding",
        "nasdaq100_microstructure",
        "sp500_equity_option_analytics",
        "us_firm_characteristics",
        "fx_pairs",
        "cme_futures",
        "sp500_options",
        "us_equities_panel",
    }
)


# 阶段映射：章节编号 -> case_studies/{strategy}/ 下的子目录。
# 仅作为文档参考；notebook 仍直接使用字符串字面量。
# 2026-02-25 更新为 27 章方案（旧 Ch16+21 合并到 Ch20）
CHAPTER_STAGES: dict[int, str] = {
    6: "exploration",
    7: "labels",
    8: "features",
    9: "features",  # 时间序列特征
    10: "features/text",
    11: "models/linear",
    12: "models/gbm",
    13: "models/deep_learning",
    14: "models/latent_factors",
    15: "models/causal",
    16: "backtest/simulation",
    17: "backtest/portfolio",
    18: "backtest/costs",
    19: "backtest/risk",
    20: "synthesis",
}


# =============================================================================
# 章节路径函数
# =============================================================================


def display_path(path: Path | str) -> str:
    """返回可移植、适合向读者展示的 Notebook 输出路径。

    在 Notebook 的 `print(...)` 中使用，使已提交的单元输出不包含特定机器的绝对路径，
    例如 `/home/<user>/...`。

    仓库内的路径即使通过符号链接访问，也应保持相对形式。
    `new-worktree.sh --case-study` 工作树通常就是这种状态：
    `run_log/`、`features/` 和 `labels/` 都是指向 `~/ml4t/artifacts/` 的链接。
    若先解析链接，就会相对于错误的根目录计算路径，并打印产物存储的绝对路径。
    """
    as_written = Path(os.path.abspath(path))
    resolved = as_written.resolve()

    for candidate in (as_written, resolved):
        for root in (_REPO_ROOT_AS_WRITTEN, REPO_ROOT):
            try:
                return str(candidate.relative_to(root))
            except ValueError:
                continue

    for variable in ("ML4T_CHAPTER_OUTPUT_DIR", "ML4T_OUTPUT_DIR", "ML4T_DATA_PATH"):
        configured_root = os.environ.get(variable)
        if not configured_root:
            continue
        configured = Path(configured_root).expanduser()
        for candidate in (as_written, resolved):
            for root in (Path(os.path.abspath(configured)), configured.resolve()):
                try:
                    relative = candidate.relative_to(root)
                except ValueError:
                    continue
                return str(Path(f"<{variable}>") / relative)
    return str(resolved)


def get_chapter_dir(chapter: int | str) -> Path:
    """获取章节目录路径。

    参数：
        chapter: 章节编号（1-27）

    返回：
        章节目录的绝对路径

    异常：
        ValueError: 章节编号无效时抛出

    示例：
        >>> get_chapter_dir(7)
        ML4T_PATH / "code/07_feature_engineering"
    """
    if isinstance(chapter, int):
        if chapter not in CHAPTERS:
            raise ValueError(f"Invalid chapter number: {chapter}. Valid: 1-27")
        return REPO_ROOT / CHAPTERS[chapter]

    # 字符串：检查子章节
    if chapter in SUB_CHAPTERS:
        return REPO_ROOT / SUB_CHAPTERS[chapter]

    raise ValueError(
        f"Invalid chapter: {chapter!r}. "
        f"Use integers 1-27 or sub-chapter IDs: {list(SUB_CHAPTERS.keys())}"
    )


def get_output_dir(
    chapter: int | str,
    strategy_id: str,
    *,
    create: bool = True,
) -> Path:
    """获取跨章节数据流的输出目录。

    这是案例研究数据跨章节流转时的主函数：
    - 第 7 章创建 features.parquet -> 第 9 章读取并评估信号
    - 第 9 章创建 signals.parquet -> 第 12 章读取并用于机器学习流程
    - 第 12 章创建 predictions.parquet -> 第 18 章读取并回测

    设置 ML4T_OUTPUT_DIR 时（例如 pytest），输出会重定向到临时目录，避免测试
    覆盖生产数据。

    参数：
        chapter: 章节编号（1-27）或子章节 ID
        strategy_id: 策略标识符（例如 "etfs", "crypto_perps_funding"）
        create: 若为 True，则在目录不存在时创建

    返回：
        输出目录路径：{chapter_dir}/output/{strategy_id}/

    示例：
        >>> get_output_dir(7, "etfs")
        PosixPath('.../07_defining_the_learning_task/output/etfs')

        >>> # 读取前一章节产物
        >>> features = pl.read_parquet(get_output_dir(7, "etfs") / "features.parquet")

        >>> # 在 ML4T_OUTPUT_DIR=/tmp/test 的测试模式中
        >>> get_output_dir(7, "etfs")
        PosixPath('/tmp/test/ch07_etfs')
    """
    import os

    # 测试模式：允许章节输出独立于案例研究输出重定向。
    test_output = os.environ.get("ML4T_CHAPTER_OUTPUT_DIR") or os.environ.get("ML4T_OUTPUT_DIR")
    if test_output:
        # 获取章节编号，用于目录命名
        if isinstance(chapter, int):
            ch_num = chapter
        else:
            # 子章节：字符串原样使用
            ch_num = chapter
        output_dir = (
            Path(test_output) / f"ch{ch_num:02d}_{strategy_id}"
            if isinstance(ch_num, int)
            else Path(test_output) / f"{ch_num}_{strategy_id}"
        )
        if create:
            output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    # 生产模式：使用正常章节输出目录
    chapter_dir = get_chapter_dir(chapter)
    output_dir = chapter_dir / "output" / strategy_id

    if create:
        output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def require_chapter_inputs(inputs: dict[Path, str]) -> None:
    """前序 Notebook 生成的必需输入缺失时，拒绝继续运行。

    章节输出被 Git 忽略（`.gitignore` 中的 `*/output/`），因此新克隆或新工作树中没有这些文件。
    如果 Notebook 用默认值替代，仍会正常运行完毕、不报错，却写出没有图表的页面。
    该页面能写入溯源记录、通过提交钩子，因此可以被提交。
    在这里抛出异常，才能使这种情况停止。

    参数：
        inputs: 每个必需路径到生成它的 Notebook 文件名主体的映射。

    异常：
        FileNotFoundError: 列出每个缺失路径及需要运行的对应 Notebook。
    """
    missing = [(path, producer) for path, producer in inputs.items() if not path.exists()]
    if not missing:
        return

    print("\n  Missing inputs produced by earlier notebooks in this chapter:\n")
    for path, producer in missing:
        print(f"    {display_path(path)}  (run {producer} first)")
    print("\n  These are chapter outputs, which are gitignored, so a fresh clone or")
    print("  worktree has none of them until the producing notebooks have run.\n")

    raise FileNotFoundError(
        "Missing chapter inputs: "
        + ", ".join(f"{display_path(path)} (from {producer})" for path, producer in missing)
    )


def get_case_study_source_dir(strategy_id: str) -> Path:
    """获取受版本控制的案例研究目录，优先使用同级开发资产。"""
    dev_case_dir = REPO_ROOT.parent / "dev" / "case_studies" / strategy_id
    if dev_case_dir.exists():
        return dev_case_dir
    return REPO_ROOT / "case_studies" / strategy_id


def get_case_study_dir(strategy_id: str, *, create: bool = True) -> Path:
    """获取某个策略的案例研究目录。

    案例研究集中放在 CASE_STUDIES_DIR 下（默认：repo_root/case_studies/）。
    每个策略都有自己的目录，并按阶段组织子目录：

        case_studies/{strategy_id}/
        ├── exploration/           # 第 6 章先验与 EDA
        ├── labels/                # 第 7 章标签与评估
        ├── features/              # 第 8-10 章特征工程
        ├── models/                # 第 11-15 章机器学习模型
        │   ├── linear/            # Ch11
        │   ├── gbm/               # Ch12
        │   ├── deep_learning/     # Ch13
        │   ├── latent_factors/    # Ch14
        │   └── causal/            # Ch15
        ├── backtest/              # 第 16-19 章策略实现
        │   ├── simulation/        # Ch16
        │   ├── portfolio/         # Ch17
        │   ├── costs/             # Ch18
        │   └── risk/              # Ch19
        └── synthesis/             # 第 20 章策略开发综合

    设置 ML4T_OUTPUT_DIR 时（例如 pytest），输出会重定向到临时目录，避免测试
    覆盖生产数据。

    参数：
        strategy_id: 策略标识符（例如 "etfs", "crypto_perps_funding"）
        create: 若为 True，则在目录不存在时创建

    返回：
        案例研究目录路径：case_studies/{strategy_id}/

    示例：
        >>> get_case_study_dir("etfs")
        PosixPath('.../case_studies/etfs')

        >>> # 配合阶段子目录的典型用法
        >>> CASE_DIR = get_case_study_dir("etfs")
        >>> features.write_parquet(CASE_DIR / "features" / "features.parquet")

        >>> # 在 ML4T_OUTPUT_DIR=/tmp/test 的测试模式中
        >>> get_case_study_dir("etfs")
        PosixPath('/tmp/test/etfs')
    """
    import os

    # 测试模式：重定向到临时目录（避免覆盖生产数据）
    test_output = os.environ.get("ML4T_OUTPUT_DIR")
    if test_output:
        output_dir = Path(test_output) / strategy_id
    else:
        from utils import CASE_STUDIES_DIR

        output_dir = CASE_STUDIES_DIR / strategy_id

    if create:
        output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


# =============================================================================
# 注册表访问
# =============================================================================


def registry_readonly_uri(registry: Path | str) -> str:
    """为案例研究注册表构建只读 SQLite URI。

    ``mode=ro`` 才使连接只读。``immutable=1`` 向 SQLite 作出的是另一项承诺：
    文件在打开期间不会变化。基于这一承诺，SQLite 跳过加锁，也不打开 ``-wal`` 配套文件，
    因而读取的是主文件在最近几次提交之前保存的内容。

    只有一种注册表符合这一承诺：由 ``scripts/download_artifacts.py`` 安装的注册表。
    安装器按清单验证发布包后，会使整个 ``run_log`` 目录树不可写。
    此时也必须使用该标志，因为注册表采用 WAL 模式；除非获知文件不可变，
    WAL 读取方就需要创建 ``-shm`` 配套文件，否则首次查询会抛出
    ``attempt to write a readonly database``。
    因此，是否设置该标志取决于目录是否仍可被写入，这也正是上述承诺成立的条件。
    """
    path = Path(registry).resolve()
    # `as_uri()` 对路径进行百分号编码。若直接插入原始路径，检出目录中的 `?` 或 `#`
    # 会被解释为 URI 语法，导致打开其他文件，或无法打开任何文件。
    uri = f"{path.as_uri()}?mode=ro"
    if not os.access(path.parent, os.W_OK):
        uri += "&immutable=1"
    return uri


# =============================================================================
# 数据集 ID，第 2 层命名
# =============================================================================

DATASET_IDS = frozenset(
    {
        "etf",
        "crypto",
        "futures",
        "fx",
        "equities_us",
        "equities_nasdaq100",
        "equities_sp500",
        "options_sp500",
    }
)


# =============================================================================
# 章节路径常量（用于直接导入）
# =============================================================================

CH01 = REPO_ROOT / CHAPTERS[1]
CH02 = REPO_ROOT / CHAPTERS[2]
CH03 = REPO_ROOT / CHAPTERS[3]
CH04 = REPO_ROOT / CHAPTERS[4]
CH05 = REPO_ROOT / CHAPTERS[5]
CH06 = REPO_ROOT / CHAPTERS[6]
CH07 = REPO_ROOT / CHAPTERS[7]
CH08 = REPO_ROOT / CHAPTERS[8]
CH09 = REPO_ROOT / CHAPTERS[9]
CH10 = REPO_ROOT / CHAPTERS[10]
CH11 = REPO_ROOT / CHAPTERS[11]
CH12 = REPO_ROOT / CHAPTERS[12]
CH13 = REPO_ROOT / CHAPTERS[13]
CH14 = REPO_ROOT / CHAPTERS[14]
CH15 = REPO_ROOT / CHAPTERS[15]
CH16 = REPO_ROOT / CHAPTERS[16]
CH17 = REPO_ROOT / CHAPTERS[17]
CH18 = REPO_ROOT / CHAPTERS[18]
CH19 = REPO_ROOT / CHAPTERS[19]
CH20 = REPO_ROOT / CHAPTERS[20]
CH21 = REPO_ROOT / CHAPTERS[21]
CH22 = REPO_ROOT / CHAPTERS[22]
CH23 = REPO_ROOT / CHAPTERS[23]
CH24 = REPO_ROOT / CHAPTERS[24]
CH25 = REPO_ROOT / CHAPTERS[25]
CH26 = REPO_ROOT / CHAPTERS[26]
CH27 = REPO_ROOT / CHAPTERS[27]

__all__ = [
    # 注册表
    "CHAPTERS",
    "SUB_CHAPTERS",
    "STRATEGY_IDS",
    "CHAPTER_STAGES",
    "CASE_STUDIES",  # 旧版别名
    "DATASET_IDS",
    "REPO_ROOT",
    # 函数
    "get_chapter_dir",
    "get_output_dir",
    "get_case_study_dir",
    "registry_readonly_uri",
    # 常量
    "CH01",
    "CH02",
    "CH03",
    "CH04",
    "CH05",
    "CH06",
    "CH07",
    "CH08",
    "CH09",
    "CH10",
    "CH11",
    "CH12",
    "CH13",
    "CH14",
    "CH15",
    "CH16",
    "CH17",
    "CH18",
    "CH19",
    "CH20",
    "CH21",
    "CH22",
    "CH23",
    "CH24",
    "CH25",
    "CH26",
    "CH27",
]
