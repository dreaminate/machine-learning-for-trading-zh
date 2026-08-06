"""ML4T notebook 的章节路径与数据路径管理。

本模块提供：
1. CHAPTERS：章节编号到目录名的 canonical registry
2. get_chapter_dir()：类型安全的章节路径访问
3. get_case_study_dir()：集中式案例研究 artifact store
4. get_output_dir()：章节本地输出（非案例研究数据）
5. CH01-CH27：可直接导入的章节路径常量

命名约定：
- Dataset IDs: etf, crypto, futures, fx, equities_us, equities_nasdaq100, options_sp500
- Strategy IDs: etfs, crypto_perps_funding, cme_futures, fx_pairs, us_equities_panel,
                nasdaq100_microstructure, sp500_equity_option_analytics, sp500_options,
                us_firm_characteristics

用法：
    from utils.paths import get_case_study_dir

    # 在 Ch7 写入特征
    CASE_DIR = get_case_study_dir("etfs")
    features.write_parquet(CASE_DIR / "features" / "features.parquet")

    # 在 Ch9 读取特征
    CASE_DIR = get_case_study_dir("etfs")
    features = pl.read_parquet(CASE_DIR / "features" / "features.parquet")
    predictions.write_parquet(CASE_DIR / "models" / "linear" / "predictions.parquet")

    # 章节本地输出（benchmarks、demonstrations；不是 case studies）
    from utils.paths import get_output_dir
    OUTPUT_DIR = get_output_dir(7, "benchmark_results")
"""

from pathlib import Path

# =============================================================================
# 核心路径
# =============================================================================

REPO_ROOT = Path(__file__).parent.parent.resolve()

# =============================================================================
# 章节 Registry（Single Source of Truth）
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

# 策略 ID（Tier 3 命名）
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


# Stage mapping：章节编号 -> case_studies/{strategy}/ 下的子目录。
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
    """尽可能返回相对 REPO_ROOT 的 `path`，否则原样返回。

    在 notebook 的 `print(...)` 中使用它，避免提交的 cell output 固化机器特定
    绝对路径（例如 `/home/<user>/...`）。
    """
    p = Path(path)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def get_chapter_dir(chapter: int | str) -> Path:
    """获取章节目录路径。

    Args:
        chapter: 章节编号（1-27）

    Returns:
        章节目录的绝对路径

    Raises:
        ValueError: 章节编号无效时抛出

    Examples:
        >>> get_chapter_dir(7)
        ML4T_PATH / "code/07_feature_engineering"
    """
    if isinstance(chapter, int):
        if chapter not in CHAPTERS:
            raise ValueError(f"Invalid chapter number: {chapter}. Valid: 1-27")
        return REPO_ROOT / CHAPTERS[chapter]

    # 字符串：检查 sub-chapters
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
    - Ch7 创建 features.parquet -> Ch9 读取并做 signal evaluation
    - Ch9 创建 signals.parquet -> Ch12 读取并进入 ML pipeline
    - Ch12 创建 predictions.parquet -> Ch18 读取并做 backtest

    设置 ML4T_OUTPUT_DIR 时（例如 pytest），输出会重定向到临时目录，避免测试
    覆盖生产数据。

    Args:
        chapter: 章节编号（1-27）或 sub-chapter ID
        strategy_id: 策略标识符（例如 "etfs", "crypto_perps_funding"）
        create: 若为 True，则在目录不存在时创建

    Returns:
        输出目录路径：{chapter_dir}/output/{strategy_id}/

    Examples:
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
            # Sub-chapter：字符串原样使用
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


def get_case_study_source_dir(strategy_id: str) -> Path:
    """获取受源码控制的案例研究目录；若 sibling dev assets 存在则优先使用。"""
    dev_case_dir = REPO_ROOT.parent / "dev" / "case_studies" / strategy_id
    if dev_case_dir.exists():
        return dev_case_dir
    return REPO_ROOT / "case_studies" / strategy_id


def get_case_study_dir(strategy_id: str, *, create: bool = True) -> Path:
    """获取某个策略的案例研究目录。

    案例研究集中放在 CASE_STUDIES_DIR 下（默认：repo_root/case_studies/）。
    每个策略都有自己的目录，并按 stage 组织子目录：

        case_studies/{strategy_id}/
        ├── exploration/           # Ch6 priors 与 EDA
        ├── labels/                # Ch7 labels 与 evaluation
        ├── features/              # Ch8-10 feature engineering
        ├── models/                # Ch11-15 ML models
        │   ├── linear/            # Ch11
        │   ├── gbm/               # Ch12
        │   ├── deep_learning/     # Ch13
        │   ├── latent_factors/    # Ch14
        │   └── causal/            # Ch15
        ├── backtest/              # Ch16-19 strategy implementation
        │   ├── simulation/        # Ch16
        │   ├── portfolio/         # Ch17
        │   ├── costs/             # Ch18
        │   └── risk/              # Ch19
        └── synthesis/             # Ch20 strategy development synthesis

    设置 ML4T_OUTPUT_DIR 时（例如 pytest），输出会重定向到临时目录，避免测试
    覆盖生产数据。

    Args:
        strategy_id: 策略标识符（例如 "etfs", "crypto_perps_funding"）
        create: 若为 True，则在目录不存在时创建

    Returns:
        案例研究目录路径：case_studies/{strategy_id}/

    Examples:
        >>> get_case_study_dir("etfs")
        PosixPath('.../case_studies/etfs')

        >>> # 配合 stage 子目录的典型用法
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
# 数据集 ID（Tier 2 命名）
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
